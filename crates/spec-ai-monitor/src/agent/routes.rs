use super::*;
use futures::{Stream, stream};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{
        HeaderMap,
        content::{
            Json,
            sse::{Event, KeepAlive, Sse},
        },
        error::{bad_request, forbidden, not_found},
        header, request,
        response::response_headers,
        route,
    },
};

fn valid_origin(address: SocketAddr, headers: &HeaderMap) -> bool {
    let Some(host) = headers.get("host").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    if headers.get_all("host").iter().count() != 1
        || (host != address.to_string() && host != format!("localhost:{}", address.port()))
    {
        return false;
    }
    headers
        .get_all("origin")
        .iter()
        .all(|o| o == format!("http://{host}").as_str())
        && headers
            .get("sec-fetch-site")
            .is_none_or(|v| v == "same-origin" || v == "none")
}
fn check(cx: &Cx, service: &AgentService) -> Result<()> {
    if !valid_origin(service.address, request::headers(cx)) {
        return Err(forbidden().into());
    }
    response_headers(cx).append(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response_headers(cx).append(header::X_FRAME_OPTIONS, "DENY".parse().unwrap());
    Ok(())
}
pub fn page_token(cx: &Cx) -> Result<Option<String>> {
    let Some(service) = context::<Service>(cx) else {
        return Ok(None);
    };
    check(cx, service)?;
    Ok(Some(service.key.clone()))
}
fn authorized(cx: &Cx) -> Result<&Arc<AgentService>> {
    let service = context::<Service>(cx).as_ref().ok_or_else(not_found)?;
    check(cx, service)?;
    if request::headers(cx)
        .get("x-agent-key")
        .is_none_or(|v| v != service.key.as_str())
    {
        return Err(forbidden().into());
    }
    Ok(service)
}
fn session_id(cx: &Cx) -> Result<Uuid> {
    Ok(topcoat::router::path_param_segment(cx, "id")
        .parse()
        .map_err(|_| not_found())?)
}

#[route(GET "/agent/config")]
async fn choices(cx: &Cx) -> Result<Json<Value>> {
    let c = authorized(cx)?.config();
    Ok(Json(json!({
        "workspaces":c.workspaces.iter().map(|w|json!({"id":w.id,"name":w.name})).collect::<Vec<_>>(),
        "models":c.models.iter().map(|m|json!({"id":m.id,"name":m.name})).collect::<Vec<_>>()
    })))
}

#[route(GET "/agent/settings")]
async fn settings(cx: &Cx) -> Result<Json<Value>> {
    let config = authorized(cx)?.config();
    Ok(Json(json!(config.as_ref())))
}

#[route(POST "/agent/settings")]
async fn save_settings(cx: &Cx, Json(data): Json<Config>) -> Result<Json<Value>> {
    authorized(cx)?
        .configure(data)
        .map_err(|err| bad_request(err.to_string()))?;
    Ok(Json(json!({})))
}

#[route(GET "/agent/sessions")]
async fn history(cx: &Cx) -> Result<Json<Value>> {
    let sessions = authorized(cx)?.sessions.lock().unwrap();
    let mut records = sessions.records.values().collect::<Vec<_>>();
    records.sort_by_key(|r| std::cmp::Reverse(r.updated));
    Ok(Json(json!({"active":sessions.active.as_ref().map(|a|a.0),
        "sessions":records.iter().map(|r|json!({"id":r.id,"workspace":r.workspace,"model":r.model,
            "title":r.turns.first().map(|t|t.prompt.chars().take(80).collect::<String>())})).collect::<Vec<_>>()
    })))
}

#[derive(Deserialize)]
struct Selection {
    workspace: String,
    model: String,
}
#[route(POST "/agent/sessions")]
async fn create(cx: &Cx, Json(data): Json<Selection>) -> Result<Json<Value>> {
    let service = authorized(cx)?;
    let (_, _, binding) = service
        .config()
        .resolve(&data.workspace, &data.model)
        .ok_or_else(|| bad_request("Unknown workspace or model"))?;
    let id = Uuid::new_v4();
    let r = Record {
        version: 1,
        id,
        binding,
        workspace: data.workspace,
        model: data.model,
        updated: now(),
        turns: vec![],
        cortex_gain: default_gain(),
        snapshot: None,
    };
    r.save(&service.dir)
        .map_err(|_| bad_request("Cannot save conversation"))?;
    service.sessions.lock().unwrap().records.insert(id, r);
    service.notify();
    Ok(Json(json!({"id":id})))
}

fn state(service: &AgentService, id: Uuid) -> Option<Value> {
    let sessions = service.sessions.lock().unwrap();
    let r = sessions.records.get(&id)?;
    Some(
        json!({"id":id,"workspace":r.workspace,"model":r.model,"turns":r.turns,"cortex_gain":r.cortex_gain,
        "available":service.available(r),"active":sessions.active.as_ref().map(|a|a.0)}),
    )
}

#[route(GET "/agent/sessions/{id}")]
async fn conversation(cx: &Cx) -> Result<Json<Value>> {
    Ok(Json(
        state(authorized(cx)?, session_id(cx)?).ok_or_else(not_found)?,
    ))
}

#[route(DELETE "/agent/sessions/{id}")]
async fn delete(cx: &Cx) -> Result<Json<Value>> {
    let service = authorized(cx)?;
    let id = session_id(cx)?;
    let mut sessions = service.sessions.lock().unwrap();
    if sessions.active.as_ref().is_some_and(|a| a.0 == id) {
        return Err(bad_request("Stop this turn before deleting").into());
    }
    if !sessions.records.contains_key(&id) {
        return Err(not_found().into());
    }
    fs::remove_file(service.dir.join(format!("{id}.json")))
        .map_err(|_| bad_request("Cannot delete conversation"))?;
    sessions.records.remove(&id);
    if sessions.cached.as_ref().is_some_and(|a| a.0 == id) {
        sessions.cached = None;
    }
    service.notify();
    Ok(Json(json!({})))
}

#[derive(Deserialize)]
struct Gain {
    gain: u8,
}

#[route(POST "/agent/sessions/{id}/cortex")]
async fn tune_cortex(cx: &Cx, Json(data): Json<Gain>) -> Result<Json<Value>> {
    let service = authorized(cx)?;
    let id = session_id(cx)?;
    if data.gain > spec_ai_next::neocortex::MAX_GAIN {
        return Err(bad_request("Diagnosis gain must be between 0 and 8").into());
    }
    let mut sessions = service.sessions.lock().unwrap();
    let record = sessions.records.get_mut(&id).ok_or_else(not_found)?;
    let previous = record.cortex_gain;
    record.cortex_gain = data.gain;
    if record.save(&service.dir).is_err() {
        record.cortex_gain = previous;
        return Err(bad_request("Could not save diagnosis gain").into());
    }
    drop(sessions);
    service.notify();
    Ok(Json(json!({"gain":data.gain})))
}

#[derive(Deserialize)]
struct Prompt {
    #[serde(default)]
    planning: spec_ai_next::PlanningMode,
    prompt: String,
}
#[route(POST "/agent/sessions/{id}/prompt")]
async fn prompt(cx: &Cx, Json(data): Json<Prompt>) -> Result<Json<Value>> {
    authorized(cx)?
        .start(session_id(cx)?, data.prompt, data.planning)
        .map_err(bad_request)?;
    Ok(Json(json!({})))
}
#[route(POST "/agent/sessions/{id}/cancel")]
async fn cancel(cx: &Cx) -> Result<Json<Value>> {
    let service = authorized(cx)?;
    let id = session_id(cx)?;
    let sessions = service.sessions.lock().unwrap();
    let (_, flag) = sessions
        .active
        .as_ref()
        .filter(|a| a.0 == id)
        .ok_or_else(|| bad_request("No active turn"))?;
    flag.store(true, Ordering::SeqCst);
    Ok(Json(json!({})))
}

#[derive(Deserialize)]
struct TraceRequest {
    trace_id: String,
}
#[route(POST "/agent/sessions/{id}/trace")]
async fn trace(cx: &Cx, Json(data): Json<TraceRequest>) -> Result<Json<Value>> {
    let service = authorized(cx)?;
    let sessions = service.sessions.lock().unwrap();
    let turn = sessions
        .records
        .get(&session_id(cx)?)
        .and_then(|r| {
            r.turns
                .iter()
                .find(|t| t.spans[0].trace_id == data.trace_id)
        })
        .ok_or_else(not_found)?;
    service.dashboard.restore_trace(turn.spans.clone());
    Ok(Json(json!({})))
}

#[route(GET "/agent/sessions/{id}/stream")]
async fn events(cx: &Cx) -> Result<Sse<impl Stream<Item = Result<Event>> + use<>>> {
    let service = authorized(cx)?.clone();
    let id = session_id(cx)?;
    let rx = service.changes.subscribe();
    if !service.sessions.lock().unwrap().records.contains_key(&id) {
        return Err(not_found().into());
    }
    let updates = stream::unfold((service, rx, true), move |(s, mut rx, first)| async move {
        if !first {
            rx.changed().await.ok()?;
        }
        let data = state(&s, id)?;
        Some((Ok(Event::new().data(data.to_string())), (s, rx, false)))
    });
    Ok(Sse::new(updates).keep_alive(KeepAlive::new()))
}
