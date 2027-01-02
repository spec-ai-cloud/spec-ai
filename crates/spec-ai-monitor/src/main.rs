use clap::Parser;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    spec_ai_monitor::serve(spec_ai_monitor::Args::parse()).await
}
