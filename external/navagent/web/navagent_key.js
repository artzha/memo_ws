function isLocalNavAgentDashboard() {
  return window.location.protocol === 'http:' &&
    ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
}

// HTTP settings are available before the ROS bridge connects.
async function initNavAgentSettings() {
  const panel = document.getElementById('navagentKeyPanel');
  const form = document.getElementById('navagentKeyForm');
  const input = document.getElementById('navagentKeyInput');
  const save = document.getElementById('navagentKeySave');
  const status = document.getElementById('navagentKeyStatus');
  const providers = {anthropic: 'Anthropic', openai: 'OpenAI', gemini: 'Gemini', memo: 'MEMO'};
  const request = {mode: 'same-origin', credentials: 'omit', cache: 'no-store',
    redirect: 'error', referrerPolicy: 'origin'};
  const endpoint = '/navagent/api-key';
  let provider;
  async function get(path) {
    return fetch(path, {...request, headers: {Accept: 'application/json'}, signal: AbortSignal.timeout(5000)});
  }
  try {
    const reply = await get('/navagent/profile');
    if (reply.status === 404) return;
    if (!reply.ok) throw new Error();
    const profile = await reply.json();
    provider = profile.provider;
    if (!Object.hasOwn(providers, provider) || typeof profile.model !== 'string' || !profile.model) throw new Error();
    const label = providers[provider];
    document.getElementById('navagentModel').textContent = label + ' · ' + profile.model;
    panel.hidden = false;
    if (provider === 'memo') return;
    if (!isLocalNavAgentDashboard()) {
      status.textContent = 'To set the ' + label + ' API key, open this tab on localhost or use an SSH port forward.';
      return;
    }
    const keyReply = await get(endpoint);
    if (!keyReply.ok) throw new Error();
    const state = await keyReply.json();
    if (state.provider !== provider || state.model !== profile.model || typeof state.configured !== 'boolean') {
      throw new Error();
    }
    document.getElementById('navagentKeyLabel').textContent = label + ' API key';
    status.textContent = state.configured ? 'A key is configured for this session (in memory / env, not saved to disk). Enter a new key to replace it.'
      : 'Enter an API key for ' + label + ' for this session (held in memory only, never saved to disk).';
  } catch {
    panel.hidden = false;
    status.textContent = 'NavAgent settings are unavailable. Check the dashboard service and reload.';
    return;
  }
  form.hidden = input.disabled = save.disabled = false;
  window.addEventListener('pagehide', () => { input.value = ''; });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!isLocalNavAgentDashboard() || form.hidden || save.disabled) {
      input.value = '';
      return;
    }
    if (!input.value.trim()) {
      input.value = '';
      status.textContent = 'Enter a key before saving.';
      input.focus();
      return;
    }
    const body = JSON.stringify({provider, api_key: input.value.trim()});
    input.value = '';
    input.disabled = save.disabled = true;
    status.textContent = 'Saving key…';
    try {
      const reply = await fetch(endpoint, {...request, method: 'POST',
        headers: {'Content-Type': 'application/json'}, body, signal: AbortSignal.timeout(5000)});
      if (reply.status === 409) {
        form.hidden = true;
        status.textContent = 'The active provider changed. Reload the dashboard before saving a key.';
        return;
      }
      if (!reply.ok) throw new Error();
      status.textContent = providers[provider] + ' API key set in memory for this session (not saved to disk).';
    } catch {
      status.textContent = 'Key update could not be confirmed. Check that the policy and dashboard services are running, then try again.';
    } finally {
      input.disabled = save.disabled = form.hidden;
    }
  });
}
