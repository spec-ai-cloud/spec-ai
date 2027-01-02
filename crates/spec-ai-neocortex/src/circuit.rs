//! Single agent interface to the hybrid column. Predictions precede their labels.
use crate::{
    Cortex, CorticalConfiguration, Episode, Event, Layer, Neocortex, Prediction, UnifiedCortex,
    UnifiedCorticalConfig, core::StepResult, unified::UnifiedSnapshot,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Population {
    pub neurons: usize,
    pub spikes: usize,
    pub bins: [usize; 16],
    pub soma_mv: f32,
    pub apical_mv: f32,
    pub hz: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Activity {
    pub tick: u64,
    pub steps: usize,
    pub driven: usize,
    pub active: usize,
    pub predicted: usize,
    pub anomaly: f32,
    pub feedback: f32,
    pub layers: [Population; 3],
    pub synapses: usize,
    pub gaps: usize,
    pub strengthened: usize,
    pub weakened: usize,
    pub retrograde: usize,
    pub mean_threshold: f32,
    pub pruned: usize,
    pub sprouted: usize,
    pub dopamine: f32,
    pub potassium_mm: f32,
    pub failure_probability: f32,
    pub training_examples: u64,
    pub attenuated: bool,
    pub elapsed_us: u64,
}

fn index(layer: Layer) -> usize {
    match layer {
        Layer::L4 => 0,
        Layer::L23 => 1,
        Layer::L5 => 2,
    }
}

impl Activity {
    pub(crate) fn record(&mut self, net: &Neocortex, step: &StepResult, feedback: &[f32]) {
        for &id in &step.spiked_neurons {
            let pop = &mut self.layers[index(net.neurons[id].params.layer)];
            pop.spikes += 1;
            pop.bins[((net.step as usize - 1) % self.steps) * 16 / self.steps] += 1;
        }
        self.feedback += feedback.first().copied().unwrap_or_default() / self.steps as f32;
        self.strengthened += step.strengthened;
        self.weakened += step.weakened;
        self.retrograde += step.retrograde;
        self.pruned += step.structural.pruned;
        self.sprouted += step.structural.sprouted;
    }

    pub(crate) fn finish(&mut self, net: &Neocortex) {
        for neuron in &net.neurons {
            let pop = &mut self.layers[index(neuron.params.layer)];
            pop.neurons += 1;
            self.mean_threshold += neuron.state.theta / net.neurons.len() as f32;
            pop.soma_mv += neuron.state.v_soma;
            pop.apical_mv += neuron.state.v_apical;
        }
        for pop in &mut self.layers {
            let n = pop.neurons.max(1) as f32;
            pop.soma_mv /= n;
            pop.apical_mv /= n;
            pop.hz = 1000.0 * pop.spikes as f32 / (n * net.config.dt_ms * self.steps as f32);
        }
        self.synapses = net.synapses.len();
        self.gaps = net.gap_junctions.len();
        self.dopamine = net.dopamine;
        self.potassium_mm = net.astrocyte.state.k_out_mm;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecoderUpdate {
    pub outcome: Event,
    pub failed: bool,
    pub probability_after: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CircuitSnapshot {
    network: UnifiedSnapshot,
    examples: u64,
}

pub struct Circuit {
    network: UnifiedCortex,
    examples: u64,
}

impl Circuit {
    pub fn new() -> anyhow::Result<Self> {
        let mut cfg =
            UnifiedCorticalConfig::for_configuration(CorticalConfiguration::Hybrid).with_seed(42);
        // A single compact column per conversation. No extra embedding or provider calls.
        let bio = &mut cfg.biophysical;
        bio.seed = 42;
        bio.num_classes = 2;
        bio.structural_plasticity = true;
        bio.l4_excitatory = 64;
        bio.p_l23_l5_soma = crate::ObserverConfig::default().deep_feedforward_probability;
        bio.l4_inhibitory = 8;
        bio.l23_excitatory = 64;
        bio.l23_inhibitory = 16;
        bio.l5_excitatory = 32;
        bio.l5_inhibitory = 8;
        cfg.discrete.num_columns = 128;
        cfg.discrete.sdr_dimensions = 128;
        cfg.discrete.active_bits = 8;
        cfg.discrete.activation_threshold = 4;
        cfg.discrete.cells_per_column = 6;
        Ok(Self {
            network: UnifiedCortex::new(cfg)?,
            examples: 0,
        })
    }

    pub fn snapshot(&self) -> CircuitSnapshot {
        CircuitSnapshot {
            network: self.network.snapshot(),
            examples: self.examples,
        }
    }

    pub fn from_snapshot(saved: &CircuitSnapshot) -> anyhow::Result<Self> {
        anyhow::ensure!(
            saved.network.config.configuration == CorticalConfiguration::Hybrid
                && saved.network.config.biophysical.num_classes == 2
                && saved
                    .network
                    .decoder
                    .as_ref()
                    .is_some_and(|d| d.weights().len() == 2),
            "incompatible circuit snapshot"
        );
        Ok(Self {
            network: UnifiedCortex::from_snapshot(saved.network.clone())?,
            examples: saved.examples,
        })
    }

    pub fn predict(
        &mut self,
        memory: &Cortex,
        episode: &Episode,
        embedding: &[f32],
        gain: u8,
    ) -> anyhow::Result<Prediction> {
        let start = std::time::Instant::now();
        let mut prediction = memory.predict(episode, gain);
        let mut input = embedding.to_vec();
        input.resize(embedding.len() + Event::Verification as usize + 1, 0.0);
        input[embedding.len() + prediction.current as usize] = 0.5;
        let drive = self.network.projection().encode(&input);
        let (_, mut activity) = self.network.advance(&drive)?;
        activity.failure_probability = self.network.decoded_probs()[1];
        activity.training_examples = self.examples;
        // Only attenuate an established bias. A cold decoder cannot create a retry.
        if prediction.offset > 0 && self.examples >= 8 && activity.failure_probability < 0.25 {
            prediction.offset /= 2;
            activity.attenuated = true;
        }
        activity.elapsed_us = start.elapsed().as_micros() as u64;
        prediction.activity = Some(activity);
        Ok(prediction)
    }

    /// Each executed batch or rejected request labels the preceding L5 readout once.
    pub fn observe(&mut self, outcome: Event) -> DecoderUpdate {
        let failed = outcome.failure();
        self.network.train_decoder(usize::from(failed));
        self.network.set_reward(if failed { -1.0 } else { 1.0 });
        self.examples += 1;
        DecoderUpdate {
            outcome,
            failed,
            probability_after: self.network.decoded_probs()[1],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(circuit: &mut Circuit) -> Activity {
        let mut a = circuit
            .predict(
                &Cortex::default(),
                &Episode::default(),
                &[0.5, -0.2, 0.7],
                4,
            )
            .unwrap()
            .activity
            .unwrap();
        a.elapsed_us = 0;
        a
    }

    #[test]
    fn restored_decoder_and_remodeled_column_reproduce_the_next_window() {
        let mut circuit = Circuit::new().unwrap();
        let net = circuit.network.laminar_mut().unwrap();
        net.config.structural_interval_steps = 100;
        net.config.prune_threshold = 0.5;
        let first = tick(&mut circuit);
        assert!(first.pruned > 0);
        circuit.observe(Event::Edit);
        let saved = serde_json::to_vec(&circuit.snapshot()).unwrap();
        let mut restored =
            Circuit::from_snapshot(&serde_json::from_slice(&saved).unwrap()).unwrap();
        let actual = tick(&mut restored);
        let expected = tick(&mut circuit);
        assert_eq!(actual, expected);
        assert_eq!(actual.training_examples, 1);
        assert!(actual.feedback > 0.0);
    }

    #[test]
    fn long_session_preserves_finite_layer_signals_through_remodeling() {
        let mut circuit = Circuit::new().unwrap();
        let mut updates = 0;
        for i in 0..102 {
            let a = tick(&mut circuit);
            assert_eq!(a.tick, i + 1);
            assert!(
                a.layers
                    .iter()
                    .all(|p| p.apical_mv.is_finite() && p.soma_mv.is_finite())
            );
            assert!((0.0..=1.0).contains(&a.failure_probability));
            updates += a.strengthened + a.weakened;
            circuit.observe(if i % 2 == 0 {
                Event::Read
            } else {
                Event::Execution
            });
        }
        assert!(updates > 0);
    }
}
