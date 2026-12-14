// Changing an experiment or a run: the verbs of the Manage menus on the
// Experiments and Results pages.  Needs chrome.js, dialog.js and campaign.js.
const MLActions = (function () {
  // Run statuses, by what can be done to a run in them.
  const RUN = {
    active: ["pending", "dispatched", "running"],         // can be cancelled
    retryable: ["failed", "cancelled"],                    // what "Retry failed" re-queues
    unsuccessful: ["failed", "cancelled", "xfailed"],     // can be retried or purged
    finished: ["done", "pruned", "failed", "xfailed", "cancelled"],   // can be moved or deleted
  };

  const expUrl = expId => `/api/experiments/${encodeURIComponent(expId)}`;
  const send = (url, method, body) => apiFetch(url, body === undefined ? { method } : {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  // "" when it worked, else what went wrong.
  async function errorOf(r) {
    if (r.ok) return "";
    const body = await r.json().catch(() => ({}));
    return body.error || `HTTP ${r.status}`;
  }

  // The requests themselves, asking nothing: each resolves to "" or the error.
  const request = {
    setStatus: async (expId, status) => errorOf(await send(`${expUrl(expId)}/status`, "PUT", { status })),
    setCampaign: async (expId, campaign) => errorOf(await send(`${expUrl(expId)}/campaign`, "PUT", { campaign })),
    rename: async (expId, name) => errorOf(await send(`${expUrl(expId)}/name`, "PUT", { name })),
    remove: async expId => errorOf(await send(expUrl(expId), "DELETE")),
    runs: async (expId, op, body) => errorOf(await send(`${expUrl(expId)}/jobs/${op}`, "POST", body)),
  };

  // Alert on an error; true when there was none.
  async function reported(err, what) {
    if (err) await mlAlert(`${what} failed: ${err}`);
    return !err;
  }

  // Ask for a campaign to move to, from *all* experiments' campaigns; the ones
  // in *here* can't be picked when that is the only one.  The trimmed name, or null.
  async function pickCampaign(title, all, here) {
    const counts = new Map();
    for (const e of all) counts.set(MLCampaign.campaignOf(e), (counts.get(MLCampaign.campaignOf(e)) || 0) + 1);
    const only = here.size === 1 ? [...here][0] : null;
    const items = MLCampaign.names(all).map(c => ({
      value: c, label: c,
      sub: `${counts.get(c) || 0} experiment${counts.get(c) === 1 ? "" : "s"}` + (c === only ? " · here now" : ""),
      disabled: c === only,
    }));
    const target = (await mlPick(title, items,
      { placeholder: "Search campaigns", create: { label: "New campaign…", prompt: "Name of the new campaign:" } }))?.trim();
    return target || null;
  }

  // The new name, or null.
  async function renameExperiment(exp) {
    const current = exp.name || exp.experiment_id;
    const name = await mlPrompt("Rename experiment:", current, { okLabel: "Rename" });
    if (name === null || name === current) return null;
    if (!name) { await mlAlert("Name cannot be empty."); return null; }
    return await reported(await request.rename(exp.experiment_id, name), "Rename") ? name : null;
  }

  // The campaign it moved to, or null.  *all*: every experiment, for the list.
  async function moveToCampaign(exp, all) {
    const current = MLCampaign.campaignOf(exp);
    const target = await pickCampaign(`Move "${exp.name || exp.experiment_id}" to campaign:`, all, new Set([current]));
    if (!target || target === current) return null;
    return await reported(await request.setCampaign(exp.experiment_id, target), "Move") ? target : null;
  }

  // Pause ("paused"), unpause ("running") or stop ("aborted", after asking).
  async function setStatus(expId, status) {
    if (status === "aborted" && !(await mlConfirm(`Stop ${expId}?\n\nAll unfinished runs are cancelled.`, { confirmLabel: "Stop" }))) return false;
    return reported(await request.setStatus(expId, status), "That");
  }

  async function deleteExperiment(expId) {
    if (!await mlConfirm(`Delete experiment "${expId}" and all its jobs?`, { confirmLabel: "Delete" })) return false;
    return reported(await request.remove(expId), "Delete");
  }

  // POST to /api/experiments/{id}/jobs/{op}, reporting a failure.
  async function postRuns(expId, op, body, label) {
    return reported(await request.runs(expId, op, body), label);
  }

  // The experiment it moved to, or null.  *all*: every experiment, for the list.
  async function moveRun(expId, runId, all) {
    const here = MLCampaign.campaignOf(all.find(e => e.experiment_id === expId));
    const target = await mlPick(`Move run ${runId}, with its metrics, logs and files, to:`,
      mlExperimentItems(all, { exclude: [expId], campaign: here }), { placeholder: "Search experiments" });
    if (!target) return null;
    return (await postRuns(expId, "move", { run_ids: [runId], to: target }, "Move")) ? target : null;
  }

  async function purgeRun(expId, runId) {
    if (!(await mlConfirm(`Delete run ${runId}?\n\nIts record, metrics, logs and files are removed for good.`, { confirmLabel: "Delete" }))) return false;
    return postRuns(expId, "purge", { run_ids: [runId] }, "Delete");
  }

  return {
    RUN, expUrl, request, pickCampaign,
    renameExperiment, moveToCampaign, setStatus, deleteExperiment, postRuns, moveRun, purgeRun,
  };
})();
