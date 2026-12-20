(function (root, factory) {
    if (typeof module === 'object' && module.exports) {
        module.exports = factory();
    } else {
        root.createKaraokeViewerController = factory().createKaraokeViewerController;
    }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
    function createKaraokeViewerController(options) {
        const opts = options || {};
        const baseUrl = String(opts.baseUrl || '');
        const fetchFn = opts.fetchImpl || (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
        const EventSourceCtor = opts.EventSourceImpl !== undefined
            ? opts.EventSourceImpl
            : (typeof EventSource !== 'undefined' ? EventSource : null);
        const sendBeaconFn = opts.sendBeaconImpl || (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function'
            ? navigator.sendBeacon.bind(navigator)
            : null);

        const onLoadSong = typeof opts.onLoadSong === 'function' ? opts.onLoadSong : () => {};
        const onLyricsUpdate = typeof opts.onLyricsUpdate === 'function' ? opts.onLyricsUpdate : () => {};
        const onStateChange = typeof opts.onStateChange === 'function' ? opts.onStateChange : () => {};
        const onRender = typeof opts.onRender === 'function' ? opts.onRender : () => {};
        const onDebug = typeof opts.onDebug === 'function' ? opts.onDebug : () => {};
        const onMicTelemetry = typeof opts.onMicTelemetry === 'function' ? opts.onMicTelemetry : () => {};
        const nowFn = opts.nowImpl || (() => Date.now());

        let state = null;
        let lastVersion = -1;
        let lastSongVersion = -1;
        let lastLyricsVersion = -1;
        let lastSeekVersion = -1;
        let lastAckedVersion = 0;
        let confidenceThreshold = 0.5;

        let timelineTime = 0;
        let timelineIsPlaying = false;
        let timelineStartedAt = null;

        let eventSource = null;
        let heartbeatTimer = null;
        let renderTimer = null;
        let destroyed = false;

        function url(path) {
            return baseUrl ? `${baseUrl}${path}` : path;
        }

        function getTimelineTime() {
            if (!timelineIsPlaying || timelineStartedAt === null) {
                return Math.max(0, timelineTime);
            }
            const elapsed = Math.max(0, (nowFn() - timelineStartedAt) / 1000);
            const dur = state && Number(state.duration || 0) > 0 ? Number(state.duration) : 0;
            return dur > 0 ? Math.min(elapsed, dur) : elapsed;
        }

        function setTimeline(timeSeconds, playing) {
            timelineTime = Math.max(0, Number(timeSeconds || 0));
            timelineIsPlaying = !!playing;
            timelineStartedAt = timelineIsPlaying ? (nowFn() - timelineTime * 1000) : null;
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

        async function ackVersion(version) {
            const v = Number(version || 0);
            if (v <= lastAckedVersion) return;
            lastAckedVersion = v;
            await postJson('/api/viewer/ack', { version: v });
        }

        function applySnapshot(snapshot, source) {
            if (!snapshot || typeof snapshot !== 'object') return;
            const incomingVersion = Number(snapshot.version || 0);
            if (source !== 'tick' && incomingVersion < lastVersion) return;
            if (source === 'tick' && incomingVersion < lastVersion) return;

            const prevStatus = state ? state.status : null;
            state = snapshot;
            if (incomingVersion > lastVersion) {
                lastVersion = incomingVersion;
            }

            if (snapshot.confidenceThreshold !== undefined) {
                confidenceThreshold = Number(snapshot.confidenceThreshold);
            }

            const incomingSongVersion = Number(snapshot.songVersion || 0);
            const incomingLyricsVersion = Number(snapshot.lyricsVersion || 0);
            const incomingSeekVersion = Number(snapshot.seekVersion || 0);
            const songChanged = incomingSongVersion !== lastSongVersion;
            const lyricsChanged = incomingLyricsVersion !== lastLyricsVersion;
            const seekChanged = incomingSeekVersion !== lastSeekVersion;

            if (songChanged) {
                lastSongVersion = incomingSongVersion;
                lastLyricsVersion = incomingLyricsVersion;
                onLoadSong(snapshot.song || null);
                onDebug('loadSong', { songVersion: incomingSongVersion, title: snapshot.song ? snapshot.song.title : null });
            } else if (lyricsChanged) {
                lastLyricsVersion = incomingLyricsVersion;
                const nextLyrics = snapshot.song && Array.isArray(snapshot.song.lyrics) ? snapshot.song.lyrics : [];
                onLyricsUpdate(nextLyrics);
                onDebug('updateLyrics', { lyricsVersion: incomingLyricsVersion, lyricCount: nextLyrics.length });
            }

            const targetPlaying = snapshot.status === 'playing';
            const targetTime = Math.max(0, Number(snapshot.effectivePosition ?? snapshot.position ?? 0));
            const localTime = getTimelineTime();
            const drift = Math.abs(localTime - targetTime);
            const statusChanged = snapshot.status !== prevStatus || targetPlaying !== timelineIsPlaying;

            if (songChanged || seekChanged || statusChanged || drift > 0.25) {
                lastSeekVersion = incomingSeekVersion;
                setTimeline(targetTime, targetPlaying);
                onRender(targetTime);
            }

            onStateChange(Object.assign({}, snapshot, {
                confidenceThreshold,
                currentTime: getTimelineTime(),
            }));

            if (source !== 'tick' && incomingVersion > lastAckedVersion) {
                ackVersion(incomingVersion);
            }
        }

        async function hydrate() {
            if (!fetchFn) return null;
            try {
                const resp = await fetchFn(url('/api/state'), { cache: 'no-store' });
                if (!resp || !resp.ok) return null;
                const snapshot = await resp.json();
                applySnapshot(snapshot, 'hydrate');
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
            eventSource = new EventSourceCtor(url('/api/events?client=viewer'));
            eventSource.addEventListener('state', (ev) => {
                try {
                    applySnapshot(JSON.parse(ev.data), 'sse');
                } catch (e) {}
            });
            eventSource.addEventListener('tick', (ev) => {
                try {
                    applySnapshot(JSON.parse(ev.data), 'tick');
                } catch (e) {}
            });
            eventSource.addEventListener('mic', (ev) => {
                try {
                    onMicTelemetry(JSON.parse(ev.data));
                } catch (e) {}
            });
            eventSource.onerror = () => {
                onDebug('sseError');
            };
        }

        function notifyClosed() {
            const target = url('/api/viewer/closed');
            if (sendBeaconFn) {
                try {
                    const blob = typeof Blob !== 'undefined'
                        ? new Blob(['{}'], { type: 'application/json' })
                        : '{}';
                    sendBeaconFn(target, blob);
                    return;
                } catch (e) {}
            }
            if (fetchFn) {
                try {
                    fetchFn(target, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: '{}',
                        keepalive: true,
                    });
                } catch (e) {}
            }
        }

        function sendHeartbeat() {
            if (destroyed) return;
            postJson('/api/viewer/heartbeat', { version: lastAckedVersion });
        }

        function start() {
            destroyed = false;
            hydrate();
            connectSse();
            if (typeof setInterval === 'function') {
                heartbeatTimer = setInterval(sendHeartbeat, 3000);
                renderTimer = setInterval(() => {
                    const t = getTimelineTime();
                    timelineTime = t;
                    onRender(t);
                }, 100);
            }
        }

        function destroy(sendCloseBeacon = false) {
            destroyed = true;
            if (heartbeatTimer) { clearInterval(heartbeatTimer); heartbeatTimer = null; }
            if (renderTimer) { clearInterval(renderTimer); renderTimer = null; }
            if (eventSource) {
                try { eventSource.close(); } catch (e) {}
                eventSource = null;
            }
            if (sendCloseBeacon) {
                notifyClosed();
            }
        }

        return {
            start,
            destroy,
            hydrate,
            notifyClosed,
            sendHeartbeat,
            getTimelineTime,
            getConfidenceThreshold: () => confidenceThreshold,
            getState: () => state,
            getLastAckedVersion: () => lastAckedVersion,
        };
    }

    return { createKaraokeViewerController };
});
