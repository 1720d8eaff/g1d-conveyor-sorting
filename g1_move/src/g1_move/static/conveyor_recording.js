"use strict";

(() => {
  if (window.location.pathname.replace(/\/+$/, "") !== "/hardware") return;
  const node = id => document.getElementById("hardware-recording" + (id ? "-" + id : ""));
  if (!node("")) return;
  const labels = {unlabeled: "未标注", success: "成功", failure: "失败"};
  const statuses = {recording: "内存暂存中", finishing: "正在结束暂存", pending_save: "内存暂存 · 待你选择保存", saving: "正在保存", finished: "已保存", interrupted: "已保存中断记录"};
  const persisted = row => row?.persisted === true && ["finished", "interrupted"].includes(row.status);
  const awaitingSave = row => row?.status === "pending_save";
  const settled = row => awaitingSave(row) || persisted(row);
  const number = value => typeof value === "number" && Number.isFinite(value);
  let snapshot = null, selectedId = null, lastActiveId = null, pending = false, alive = true, timer, revision = 0, actionError = "";
  let rows = new Map();
  const drafts = new Map();

  function captureDraft() {
    if (selectedId) drafts.set(selectedId, {label: node("label").value, note: node("note").value});
  }
  function showDraft() {
    const row = rows.get(selectedId);
    const draft = drafts.get(selectedId) || {label: row?.label || "unlabeled", note: row?.note || ""};
    node("label").value = Object.hasOwn(labels, draft.label) ? draft.label : "unlabeled";
    node("note").value = draft.note;
  }
  function updateControls() {
    const available = snapshot?.available === true;
    const row = rows.get(selectedId), editable = available && settled(row) && !pending;
    const finishing = [...rows.values()].some(item => ["finishing", "saving"].includes(item.status));
    node("start").disabled = !available || pending || snapshot?.recording === true || finishing;
    node("stop").disabled = !available || pending || snapshot?.recording !== true;
    node("episode").disabled = !rows.size || pending;
    for (const id of ["label", "note", "save"]) node(id).disabled = !editable;
    node("save").textContent = persisted(row) ? "保存标注" : "保存本轮数据到本地";
    node("discard").hidden = !awaitingSave(row);
    node("discard").disabled = !available || !awaitingSave(row) || pending;
    node("note-hint").textContent = !settled(row) ? "记录结束后可标注；失败时可填写现场原因，最多 2000 字。" :
      node("label").value === "failure" ? "失败备注入口：请描述现场发生了什么，例如碰偏、抓空、滑落或规划中断。最多 2000 字。" :
        "结果由你根据现场确认；备注可记录落点、闭手时机和夹持情况，最多 2000 字。";
    node("downloads").hidden = !persisted(row);
    for (const [id, kind] of [["csv", "trajectory.csv"], ["jsonl", "samples.jsonl"], ["metadata", "metadata.json"]]) {
      if (persisted(row)) node(id).href = "/api/hardware-recording/download?id=" + encodeURIComponent(row.id) + "&kind=" + encodeURIComponent(kind);
      else node(id).removeAttribute("href");
    }
  }

  function render(value) {
    if (!value || typeof value !== "object") return;
    snapshot = value;
    const previousSelection = selectedId;
    const previousRow = rows.get(selectedId), draft = drafts.get(selectedId);
    const unsaved = draft && (draft.label !== (previousRow?.label || "unlabeled") || draft.note !== (previousRow?.note || ""));
    rows = new Map((Array.isArray(value.recent) ? value.recent : []).filter(row => row && typeof row.id === "string").map(row => [row.id, row]));
    if (value.active && typeof value.active.id === "string") rows.set(value.active.id, value.active);
    if (unsaved && previousRow && !rows.has(previousRow.id)) rows.set(previousRow.id, previousRow);
    if (value.active?.id && value.active.id !== lastActiveId && !unsaved) selectedId = value.active.id;
    if (value.active?.id) lastActiveId = value.active.id;
    if (!selectedId || !rows.has(selectedId)) selectedId = value.active?.id || rows.keys().next().value || null;
    const options = [...rows.values()].map(row => {
      const option = document.createElement("option");
      option.value = row.id;
      option.textContent = [row.started_at || row.id, labels[row.label] || "未标注", statuses[row.status] || row.status].filter(Boolean).join(" · ");
      return option;
    });
    if (!options.length) {
      const empty = document.createElement("option");
      empty.value = ""; empty.textContent = "尚无记录"; options.push(empty);
    }
    node("episode").replaceChildren(...options);
    node("episode").value = selectedId || "";
    if (previousSelection !== selectedId || !previousSelection) showDraft();
    const row = rows.get(selectedId), active = value.active;
    const awaitingCount = [...rows.values()].filter(awaitingSave).length;
    node("status").textContent = value.available !== true ? "记录器不可用" : value.recording === true ? "● 内存暂存中 · 未保存" :
      [...rows.values()].some(item => item.status === "finishing") ? "正在结束内存暂存" :
        [...rows.values()].some(item => item.status === "saving") ? "正在按你的选择保存到本地" :
          awaitingCount ? `${awaitingCount} 轮待你选择保存` : "等待下一轮暂存";
    const count = number(active?.sample_count) ? active.sample_count : 0;
    const rate = number(value.rate_hz) ? value.rate_hz + " Hz" : "待读取";
    node("readout").textContent = (active ? `本轮 ${active.id} · 已在内存暂存 ${count} 条；` : awaitingCount ? `${awaitingCount} 轮数据仅暂存在内存；` : "当前没有正在采集的实验；") +
      `采样目标 ${rate}` + (number(active?.effective_rate_hz) ? ` · 实际 ${active.effective_rate_hz.toFixed(1)} Hz` : "") +
      (value.directory ? ` · 点击保存后写入：${value.directory}` : "");
    node("selection").textContent = row ? `所选实验 ${row.id} · ${statuses[row.status] || row.status || "状态未知"} · ${number(row.sample_count) ? row.sample_count : 0} 条 · ${persisted(row) ? "已保存标注" : "当前标注"}：${labels[row.label] || "未标注"}` +
      (number(row.duration_s) ? ` · ${row.duration_s.toFixed(1)} 秒` : "") : "尚无实验记录。";
    node("error").hidden = !(actionError || value.error);
    node("error").textContent = actionError || value.error || "";
    updateControls();
  }

  async function request(action, fields = {}) {
    if (pending) return;
    captureDraft();
    pending = true; revision += 1; updateControls();
    actionError = "";
    node("message").textContent = "";
    node("error").hidden = true;
    const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 10000);
    try {
      const bootstrap = await fetch("/api/control-token", {cache: "no-store", signal: controller.signal});
      if (!bootstrap.ok) throw new Error("无法读取网页操作凭据，请刷新后重试。");
      const {token} = await bootstrap.json();
      const response = await fetch("/api/hardware-recording", {method: "POST", headers: {"Content-Type": "application/json", "X-Control-Token": token},
        body: JSON.stringify({action, ...fields}), signal: controller.signal});
      const value = await response.json();
      if (!response.ok || value.accepted === false) throw new Error(value.error || "记录操作未完成，请重试。");
      if (action === "start" && value.active?.id) selectedId = null;
      if (action === "annotate" || action === "save") drafts.set(fields.episode_id, {label: fields.label, note: fields.note});
      if (action === "discard") {drafts.delete(fields.episode_id); selectedId = null;}
      render(value);
      node("message").textContent = action === "annotate" ? "人工结果与备注已保存。" : action === "save" ? "本轮数据、人工结果与备注已保存到本地。" :
        action === "discard" ? "本轮暂存数据已丢弃，没有保存到本地。" : action === "start" ? "已开始内存暂存，尚未保存到本地。" : "已结束数据采集，本轮数据仅在内存中；点击保存才写入本地，机器人动作不受影响。";
    } catch (error) {
      actionError = "操作失败：" + error.message + "；你的结果和备注仍保留在输入框中。";
      node("error").hidden = false;
      node("error").textContent = actionError;
    } finally {
      clearTimeout(timeout); pending = false; updateControls();
    }
  }

  async function poll() {
    const atRevision = revision, controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch("/api/hardware-recording", {cache: "no-store", signal: controller.signal});
      if (!response.ok) throw new Error("读取记录状态失败（" + response.status + "）");
      const value = await response.json();
      if (alive && !pending && atRevision === revision) render(value);
    } catch (error) {
      if (alive && !pending && atRevision === revision) {
        snapshot = snapshot ? {...snapshot, available: false} : {available: false};
        node("status").textContent = "记录状态暂不可用";
        node("error").hidden = false; node("error").textContent = error.message;
        updateControls();
      }
    } finally {
      clearTimeout(timeout);
      if (alive) timer = setTimeout(poll, 1500);
    }
  }

  node("start").addEventListener("click", () => {if (!node("start").disabled) return request("start");});
  node("stop").addEventListener("click", () => {if (!node("stop").disabled) return request("stop");});
  node("save").addEventListener("click", () => {
    if (!node("save").disabled) return request(awaitingSave(rows.get(selectedId)) ? "save" : "annotate",
      {episode_id: selectedId, label: node("label").value, note: node("note").value});
  });
  node("discard").addEventListener("click", () => {
    if (!node("discard").disabled) return request("discard", {episode_id: selectedId});
  });
  node("episode").addEventListener("change", () => {
    captureDraft(); selectedId = node("episode").value;
    showDraft(); node("message").textContent = ""; render(snapshot);
  });
  node("label").addEventListener("change", () => {captureDraft(); updateControls();});
  node("note").addEventListener("input", captureDraft);
  window.addEventListener("pagehide", () => {alive = false; clearTimeout(timer);});
  node("").hidden = false;
  window.G1HardwareRecording = {render};
  poll();
})();
