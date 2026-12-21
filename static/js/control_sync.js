(function (root, factory) {
    if (typeof module === 'object' && module.exports) {
        module.exports = factory();
    } else {
        root.createKaraokeControlController = factory().createKaraokeControlController;
    }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
    function clamp(value, min, max) {
        const n = Number(value);
        if (!Number.isFinite(n)) return min;
        return Math.max(min, Math.min(max, n));
    }

    function formatTime(seconds) {
        const total = Math.max(0, Math.floor(Number(seconds || 0)));
        const minutes = Math.floor(total / 60);
        const secs = total % 60;
        return String(minutes).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
    }

    function createKaraokeControlController(options) {
        const opts = options || {};
        const baseUrl = String(opts.baseUrl || '');
        const fetchFn = opts.fetchImpl || (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
        const EventSourceCtor = opts.EventSourceImpl !== undefined
            ? opts.EventSourceImpl
            : (typeof EventSource !== 'undefined' ? EventSource : null);
        const openWindowFn = opts.openWindowImpl || (typeof window !== 'undefined' && typeof window.open === 'function'
            ? window.open.bind(window)
            : () => null);
        const onStateChange = typeof opts.onStateChange === 'function' ? opts.onStateChange : () => {};
        const onTimeUpdate = typeof opts.onTimeUpdate === 'function' ? opts.onTimeUpdate : () => {};
        const onWarning = typeof opts.onWarning === 'function' ? opts.onWarning : () => {};
        const onAudioBlocked = typeof opts.onAudioBlocked === 'function' ? opts.onAudioBlocked : () => {};
        const onAudioLoad = typeof opts.onAudioLoad === 'function' ? opts.onAudioLoad : () => {};
        const onMicTelemetry = typeof opts.onMicTelemetry === 'function' ? opts.onMicTelemetry : () => {};

        const instrumentalAudio = opts.instrumentalAudio || null;
        const vocalsAudio = opts.vocalsAudio || null;
        const getVolumes = typeof opts.getVolumes === 'function' ? opts.getVolumes : null;
        const setAudioVolumes = typeof opts.setAudioVolumes === 'function' ? opts.setAudioVolumes : null;

        let state = null;
        let lastSongVersion = -1;
        let lastSeekVersion = -1;
        let isSeeking = false;
        let seekPreviewTime = 0;
        let destroyed = false;
        let eventSource = null;
        let popupRef = null;
        let popupBlocked = false;
        let syncTimer = null;
        let popupWatchTimer = null;
        let lastReportedAt = 0;

        function url(path) {
            return baseUrl ? `${baseUrl}${path}` : path;
        }

        function getPopupOpen() {
            return !!(popupRef && !popupRef.closed);
        }

        function getEffectiveViewerConnected() {
            if (state && state.viewerConnected) return true;
            return getPopupOpen();
        }

        function isNativeAudio(targetState) {
            const s = targetState || state;
            return !!(s && s.audioMode === 'native');
        }

        function emitState() {
            if (!state) return;
            onStateChange(Object.assign({}, state, {
                popupOpen: getPopupOpen(),
                popupBlocked,
                isSeeking,
                seekPreviewTime,
            }));
        }

        async function postJson(path, body) {
            if (!fetchFn) return null;
            try {
                const resp = await fetchFn(url(path), {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body || {}),
                });
                if (!resp || !resp.ok) return null;
                return await resp.json();
            } catch (err) {
                return null;
            }
        }

        async function sendCommand(command, extra) {
            const payload = Object.assign({ command }, extra || {});
            const nextState = await postJson('/api/command', payload);
            if (nextState && typeof nextState === 'object' && typeof nextState.version === 'number') {
                applyServerState(nextState, 'command');
            }
            return nextState;
        }

        function applyVolumesFromState(nextState) {
            const instVol = clamp(nextState.instrumentalVolume, 0, 1);
            const vocVol = clamp(nextState.vocalsVolume, 0, 1);
            if (setAudioVolumes) {
                setAudioVolumes(instVol, vocVol);
                return;
            }
            if (instrumentalAudio) instrumentalAudio.volume = instVol;
            if (vocalsAudio) vocalsAudio.volume = vocVol;
        }

        function pauseAudioElements() {
            if (instrumentalAudio && typeof instrumentalAudio.pause === 'function') {
                try { instrumentalAudio.pause(); } catch (e) {}
            }
            if (vocalsAudio && typeof vocalsAudio.pause === 'function') {
                try { vocalsAudio.pause(); } catch (e) {}
            }
        }

        function seekAudioElements(timeSeconds) {
            const target = Math.max(0, Number(timeSeconds || 0));
            if (instrumentalAudio) {
                try { instrumentalAudio.currentTime = target; } catch (e) {}
            }
            if (vocalsAudio) {
                try { vocalsAudio.currentTime = target; } catch (e) {}
            }
        }

        function attemptPlayAudio() {
            if (!instrumentalAudio || typeof instrumentalAudio.play !== 'function') {
                return Promise.resolve(true);
            }
            let instPromise;
            try {
                instPromise = instrumentalAudio.play();
            } catch (err) {
                instPromise = Promise.reject(err);
            }
            if (vocalsAudio && vocalsAudio.src && typeof vocalsAudio.play === 'function') {
                try {
                    const vp = vocalsAudio.play();
                    if (vp && typeof vp.catch === 'function') vp.catch(() => {});
                } catch (e) {}
            }
            return Promise.resolve(instPromise).then(() => true).catch(() => {
                pauseAudioElements();
                onAudioBlocked(true);
                onWarning('Click Play to resume audio (browser blocked autoplay).');
                postJson('/api/command', { command: 'audio_blocked' }).then((updated) => {
                    if (updated && typeof updated.version === 'number') {
                        applyServerState(updated, 'audio_blocked');
                    }
                });
                return false;
            });
        }

        function applyServerState(nextState, source) {
            if (!nextState || typeof nextState !== 'object') return;
            if (state && source !== 'tick' && Number(nextState.version) < Number(state.version)) {
                return;
            }
            if (state && source === 'tick' && Number(nextState.version) < Number(state.version)) {
                return;
            }

            state = nextState;

            const songChanged = Number(nextState.songVersion || 0) !== lastSongVersion;
            const seekChanged = Number(nextState.seekVersion || 0) !== lastSeekVersion;

            const native = isNativeAudio(nextState);

            if (songChanged) {
                lastSongVersion = Number(nextState.songVersion || 0);
                const song = nextState.song || null;
                if (!native) {
                    if (instrumentalAudio) {
                        const instUrl = song && song.instrumentalUrl ? String(song.instrumentalUrl) : '';
                        if (instrumentalAudio.src !== instUrl) {
                            instrumentalAudio.src = instUrl;
                            if (typeof instrumentalAudio.load === 'function') {
                                try { instrumentalAudio.load(); } catch (e) {}
                            }
                        }
                    }
                    if (vocalsAudio) {
                        const vocUrl = song && song.vocalsUrl ? String(song.vocalsUrl) : '';
                        if (vocalsAudio.src !== vocUrl) {
                            vocalsAudio.src = vocUrl;
                            if (typeof vocalsAudio.load === 'function') {
                                try { vocalsAudio.load(); } catch (e) {}
                            }
                        }
                    }
                } else {
                    pauseAudioElements();
                }
                onAudioLoad(song);
            }

            if (!native) {
                applyVolumesFromState(nextState);
            }

            if ((songChanged || seekChanged) && !isSeeking) {
                lastSeekVersion = Number(nextState.seekVersion || 0);
                const targetTime = Number(nextState.effectivePosition ?? nextState.position ?? 0);
                if (!native) {
                    seekAudioElements(targetTime);
                }
                onTimeUpdate(targetTime, Number(nextState.duration || 0));
            } else if (source === 'tick' && !isSeeking) {
                const targetTime = Number(nextState.effectivePosition ?? nextState.position ?? 0);
                onTimeUpdate(targetTime, Number(nextState.duration || 0));
            }

            if (native) {
                pauseAudioElements();
                onAudioBlocked(false);
                if (!popupBlocked) {
                    onWarning('');
                }
                if (!isSeeking) {
                    const targetTime = Number(nextState.effectivePosition ?? nextState.position ?? 0);
                    onTimeUpdate(targetTime, Number(nextState.duration || 0));
                }
            } else if (nextState.status === 'playing' && nextState.song) {
                onWarning('');
                onAudioBlocked(false);
                if (instrumentalAudio && instrumentalAudio.paused !== false) {
                    attemptPlayAudio();
                }
            } else {
                pauseAudioElements();
                if (nextState.audioBlocked) {
                    onAudioBlocked(true);
                    onWarning('Click Play to resume audio (browser blocked autoplay).');
                } else if (!popupBlocked) {
                    onWarning('');
                    onAudioBlocked(false);
                }
            }

            emitState();
        }

        function openOrFocusViewer() {
            const playerUrl = url('/player');
            const popup = openWindowFn(playerUrl, 'calvins-karaoke-player', 'popup,width=980,height=760');
            if (!popup) {
                popupBlocked = true;
                onWarning('Popup blocked — please allow popups for this site and click Open Viewer.');
                emitState();
                return null;
            }
            popupBlocked = false;
            popupRef = popup;
            try {
                if (typeof popup.focus === 'function') popup.focus();
            } catch (e) {}
            onWarning('');
            emitState();
            return popup;
        }

        async function playFromUserGesture() {
            if (!getEffectiveViewerConnected()) {
                openOrFocusViewer();
            }
            // Start / unlock browser audio synchronously within the user gesture handler when in browser mode
            if (!isNativeAudio()) {
                if (instrumentalAudio && instrumentalAudio.src && typeof instrumentalAudio.play === 'function') {
                    try {
                        const p = instrumentalAudio.play();
                        if (p && typeof p.catch === 'function') {
                            p.catch(() => {});
                        }
                    } catch (e) {}
                }
                if (vocalsAudio && vocalsAudio.src && typeof vocalsAudio.play === 'function') {
                    try {
                        const vp = vocalsAudio.play();
                        if (vp && typeof vp.catch === 'function') {
                            vp.catch(() => {});
                        }
                    } catch (e) {}
                }
            }
            return sendCommand('play');
        }

        async function togglePlayPauseFromUserGesture() {
            if (state && state.status === 'playing') {
                if (isNativeAudio()) {
                    return sendCommand('pause', {});
                }
                const pos = instrumentalAudio ? Number(instrumentalAudio.currentTime || 0) : undefined;
                pauseAudioElements();
                return sendCommand('pause', pos !== undefined ? { position: pos } : {});
            }
            return playFromUserGesture();
        }

        async function pause() {
            if (isNativeAudio()) {
                return sendCommand('pause', {});
            }
            const pos = instrumentalAudio ? Number(instrumentalAudio.currentTime || 0) : undefined;
            pauseAudioElements();
            return sendCommand('pause', pos !== undefined ? { position: pos } : {});
        }

        async function stop() {
            pauseAudioElements();
            seekAudioElements(0);
            return sendCommand('stop');
        }

        async function nextSong() {
            return sendCommand('next', { autoPlay: true });
        }

        function beginScrub(value) {
            isSeeking = true;
            seekPreviewTime = Math.max(0, Number(value || 0));
            const duration = state ? Number(state.duration || 0) : 0;
            onTimeUpdate(seekPreviewTime, duration);
            emitState();
        }

        async function commitScrub(value) {
            const target = Math.max(0, Number(value || 0));
            isSeeking = false;
            seekPreviewTime = target;
            seekAudioElements(target);
            const duration = state ? Number(state.duration || 0) : 0;
            onTimeUpdate(target, duration);
            return sendCommand('seek', { position: target });
        }

        async function setConfidenceThreshold(value) {
            return sendCommand('set_confidence', { value: clamp(value, 0, 1) });
        }

        async function setVolumes(instrumental, vocals, mic) {
            if (setAudioVolumes && !isNativeAudio()) {
                setAudioVolumes(
                    instrumental !== undefined ? clamp(instrumental, 0, 1) : (state ? state.instrumentalVolume : 1),
                    vocals !== undefined ? clamp(vocals, 0, 1) : (state ? state.vocalsVolume : 1)
                );
            }
            const body = {};
            if (instrumental !== undefined) body.instrumental = clamp(instrumental, 0, 1);
            if (vocals !== undefined) body.vocals = clamp(vocals, 0, 1);
            if (mic !== undefined) body.mic = clamp(mic, 0, 4);
            return sendCommand('set_volumes', body);
        }

        async function setMicSettings(patch) {
            const body = Object.assign({}, patch || {});
            if (body.volume !== undefined) {
                body.volume = clamp(body.volume, 0, 4);
            }
            if (body.reverb !== undefined) {
                body.reverb = clamp(body.reverb, 0, 1);
            }
            if (body.echo !== undefined) {
                body.echo = clamp(body.echo, 0, 1);
            }
            if (body.autotune !== undefined) {
                body.autotune = clamp(body.autotune, 0, 2);
            }
            for (const key of ['hpf', 'compressor', 'deesser', 'gate', 'doubler', 'harmony']) {
                if (body[key] !== undefined) {
                    body[key] = clamp(body[key], 0, 1);
                }
            }
            if (body.radio !== undefined) {
                body.radio = !!body.radio;
            }
            if (body.voiceFx !== undefined) {
                const mode = String(body.voiceFx || 'none').toLowerCase();
                body.voiceFx = ['none', 'chipmunk', 'monster', 'robot'].includes(mode) ? mode : 'none';
            }
            return sendCommand('set_mic', body);
        }

        async function fetchAudioDevices() {
            if (!fetchFn) return null;
            try {
                const resp = await fetchFn(url('/api/audio/devices'), { cache: 'no-store' });
                if (!resp || !resp.ok) return null;
                return await resp.json();
            } catch (err) {
                return null;
            }
        }

        async function reportAudioTime(force) {
            if (destroyed || isSeeking || isNativeAudio() || !instrumentalAudio || !state || !state.song) return;
            const now = Date.now();
            if (!force && (now - lastReportedAt) < 350) return;
            lastReportedAt = now;

            const currentTime = Math.max(0, Number(instrumentalAudio.currentTime || 0));
            const rawDuration = Number(instrumentalAudio.duration || 0);
            const duration = Number.isFinite(rawDuration) && rawDuration > 0 ? rawDuration : undefined;

            // Keep vocals locked to instrumental
            if (vocalsAudio && vocalsAudio.src) {
                const drift = Math.abs(Number(vocalsAudio.currentTime || 0) - currentTime);
                if (drift > 0.08) {
                    try { vocalsAudio.currentTime = currentTime; } catch (e) {}
                }
            }

            onTimeUpdate(currentTime, duration !== undefined ? duration : Number(state.duration || 0));
            await postJson('/api/sync_time', {
                position: currentTime,
                duration,
                isPlaying: !instrumentalAudio.paused,
            });
        }

        function handleAudioEnded() {
            if (destroyed) return;
            sendCommand('ended');
        }

        async function hydrate() {
            if (!fetchFn) return null;
            try {
                const resp = await fetchFn(url('/api/state'), { cache: 'no-store' });
                if (!resp || !resp.ok) return null;
                const snapshot = await resp.json();
                applyServerState(snapshot, 'hydrate');
                return snapshot;
            } catch (err) {
                return null;
            }
        }

        function connectSse() {
            if (destroyed || !EventSourceCtor) return;
            if (eventSource) {
                try { eventSource.close(); } catch (e) {}
            }
            eventSource = new EventSourceCtor(url('/api/events?client=control'));
            eventSource.addEventListener('state', (ev) => {
                try {
                    const data = JSON.parse(ev.data);
                    applyServerState(data, 'sse');
                } catch (e) {}
            });
            eventSource.addEventListener('tick', (ev) => {
                try {
                    const data = JSON.parse(ev.data);
                    applyServerState(data, 'tick');
                } catch (e) {}
            });
            eventSource.addEventListener('ack', (ev) => {
                try {
                    const data = JSON.parse(ev.data);
                    applyServerState(data, 'ack');
                } catch (e) {}
            });
            eventSource.addEventListener('mic', (ev) => {
                try {
                    const data = JSON.parse(ev.data);
                    onMicTelemetry(data);
                } catch (e) {}
            });
            eventSource.onerror = () => {
                // EventSource automatically retries; keep state intact
            };
        }

        function start() {
            destroyed = false;
            if (instrumentalAudio && typeof instrumentalAudio.addEventListener === 'function') {
                instrumentalAudio.addEventListener('timeupdate', () => {
                    if (state && state.status === 'playing') reportAudioTime(false);
                });
                instrumentalAudio.addEventListener('loadedmetadata', () => {
                    reportAudioTime(true);
                });
                instrumentalAudio.addEventListener('ended', handleAudioEnded);
            }
            hydrate();
            connectSse();

            if (typeof setInterval === 'function') {
                syncTimer = setInterval(() => {
                    if (state && state.status === 'playing' && !isSeeking) {
                        reportAudioTime(false);
                    }
                }, 400);
                popupWatchTimer = setInterval(() => {
                    if (popupRef && popupRef.closed) {
                        popupRef = null;
                        emitState();
                    }
                }, 1000);
            }
        }

        function destroy() {
            destroyed = true;
            if (syncTimer) { clearInterval(syncTimer); syncTimer = null; }
            if (popupWatchTimer) { clearInterval(popupWatchTimer); popupWatchTimer = null; }
            if (eventSource) {
                try { eventSource.close(); } catch (e) {}
                eventSource = null;
            }
        }

        return {
            start,
            destroy,
            hydrate,
            sendCommand,
            playFromUserGesture,
            togglePlayPauseFromUserGesture,
            pause,
            stop,
            nextSong,
            beginScrub,
            commitScrub,
            setConfidenceThreshold,
            setVolumes,
            setMicSettings,
            fetchAudioDevices,
            openOrFocusViewer,
            reportAudioTime,
            isNativeAudio,
            getState: () => state,
            isSeeking: () => isSeeking,
            getPopupOpen,
            isPopupBlocked: () => popupBlocked,
            formatTime,
        };
    }

    return { createKaraokeControlController, formatTime };
});
