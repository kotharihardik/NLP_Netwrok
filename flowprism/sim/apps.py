"""Application demand processes.

Each class models what an application *wants* to put on the wire, before the
channel touches it.  They are deliberately written at the level a protocol
designer would recognise -- a DASH player asks for a segment every four
seconds, a 60 fps cloud-gaming stream emits one frame every 16.7 ms, a bulk
transfer runs AIMD -- rather than as arbitrary random processes.  That matters
for two reasons:

  1. The discriminative structure then lives at genuinely different timescales
     (100 us burst structure, 20 ms frame cadence, 4 s segment cadence), which
     is the thing the multi-timescale encoder is supposed to pick up.
  2. Every app that adapts does so through `Feedback`, i.e. through the channel.
     A DASH player on a 1.5 Mbps link really does walk down its ladder.  That
     closed loop is what makes condition-invariance a hard problem rather than
     an additive-noise problem.

Events are (t_send, direction, n_bytes) at *application message* granularity;
the engine packetises and pushes them through the channel.  Every generator
must yield in non-decreasing time order -- the engine asserts it.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .channel import DOWN, UP

Event = tuple[float, int, int]

# QoS intent, used by the control loop in flowprism.policy.  This is a property
# of the application, not of the model -- the model only ever predicts the class.
INTERACTIVE, STREAMING, BACKGROUND = "interactive", "streaming", "background"


class Feedback:
    """What an endpoint knows about its own path.  Updated by the engine."""

    __slots__ = ("rtt_s", "thr_down_bps", "loss_rate", "_losses")

    def __init__(self, rtt_s: float):
        self.rtt_s = rtt_s
        self.thr_down_bps = 1e7
        self.loss_rate = 0.0
        self._losses = 0

    def note_loss(self) -> None:
        self._losses += 1

    def take_losses(self) -> int:
        n, self._losses = self._losses, 0
        return n



def paced(t0: float, direction: int, nbytes: int, rate_bps: float,
          chunk: int = 12_000) -> tuple[list[Event], float]:
    """Deliver a large response as a rate-paced stream instead of one burst.

    A server does not dump a four-second video segment onto the wire in one
    instant -- the transport paces it, discovering the available rate and
    probing modestly above it.  Modelling that matters here for two reasons:
    the on/off duty cycle it produces *is* the distinguishing signature of
    segmented video, and bursting the whole segment would overflow any real
    buffer and turn every constrained condition into 75% loss.

    Returns the events and the time delivery completes, so the caller can avoid
    requesting the next segment before this one has landed.
    """
    rate = max(2.0e5, rate_bps)
    events: list[Event] = []
    sent, t = 0, t0
    while sent < nbytes:
        c = min(chunk, nbytes - sent)
        events.append((t, direction, c))
        t += c * 8.0 / rate
        sent += c
    return events, t


class App:
    name: str = "app"
    qos: str = BACKGROUND

    def run(self, fb: Feedback, rng: np.random.Generator, duration_s: float) -> Iterator[Event]:
        raise NotImplementedError


# ----------------------------------------------------------------- adaptive video


class DashVideo(App):
    """Segmented ABR video.  Requests a segment, receives it as a burst, idles."""

    name = "video_dash"
    qos = STREAMING
    LADDER = [0.3e6, 0.7e6, 1.5e6, 3.0e6, 5.0e6, 8.0e6]
    SEGMENT_S = 4.0

    def run(self, fb, rng, duration_s):
        seg = self.SEGMENT_S
        rung = 2
        t = 0.0
        startup = 3  # fill the buffer back-to-back before settling into cadence
        while t < duration_s:
            yield (t, UP, int(rng.integers(350, 600)))  # HTTP GET for the segment
            nbytes = int(self.LADDER[rung] * seg / 8)
            t_srv = t + fb.rtt_s / 2 + rng.uniform(0.005, 0.03)  # server think time
            evs, t_end = paced(t_srv, DOWN, nbytes, 1.3 * fb.thr_down_bps)
            yield from evs
            # ABR: pick the highest rung the measured goodput comfortably supports
            target = 0.75 * fb.thr_down_bps
            rung = max(0, max((i for i, b in enumerate(self.LADDER) if b <= target), default=0))
            if startup > 0:
                startup -= 1
                t = t_end
            else:
                # steady-state cadence, unless the link cannot keep up and the
                # playback buffer is draining -- then we are delivery-bound
                t = max(t + seg, t_end)


class LiveStream(App):
    """Low-latency live: one-second chunks, shallow buffer, twitchier ABR."""

    name = "live_stream"
    qos = STREAMING
    LADDER = [0.4e6, 1.0e6, 2.5e6, 4.5e6]
    SEGMENT_S = 1.0

    def run(self, fb, rng, duration_s):
        seg = self.SEGMENT_S
        rung = 1
        t = 0.0
        while t < duration_s:
            yield (t, UP, int(rng.integers(250, 450)))
            nbytes = int(self.LADDER[rung] * seg / 8)
            t_srv = t + fb.rtt_s / 2 + rng.uniform(0.002, 0.01)
            evs, t_end = paced(t_srv, DOWN, nbytes, 1.3 * fb.thr_down_bps, chunk=6_000)
            yield from evs
            target = 0.8 * fb.thr_down_bps
            rung = max(0, max((i for i, b in enumerate(self.LADDER) if b <= target), default=0))
            t = max(t + seg, t_end)


# ----------------------------------------------------------------- real time


class VideoCall(App):
    """WebRTC-style bidirectional near-CBR with periodic keyframes."""

    name = "video_call"
    qos = INTERACTIVE
    TICK = 0.02  # 50 packets/s
    KEYFRAME_S = 3.0

    def run(self, fb, rng, duration_s):
        down_bps, up_bps = 1.6e6, 1.0e6
        t = 0.0
        last_key = -self.KEYFRAME_S
        while t < duration_s:
            key = (t - last_key) >= self.KEYFRAME_S
            if key:
                last_key = t
            scale = 6.0 if key else 1.0
            d = int(down_bps * self.TICK / 8 * scale * rng.uniform(0.75, 1.25))
            u = int(up_bps * self.TICK / 8 * scale * rng.uniform(0.75, 1.25))
            yield (t, DOWN, d)
            yield (t, UP, u)
            if fb.take_losses() > 0:  # congestion control backs the encoder off
                down_bps = max(0.2e6, down_bps * 0.85)
                up_bps = max(0.15e6, up_bps * 0.85)
            else:
                down_bps = min(2.5e6, down_bps * 1.01)
                up_bps = min(1.5e6, up_bps * 1.01)
            t += self.TICK * rng.uniform(0.95, 1.05)


class CloudGaming(App):
    """Rendered remotely: heavy 60 fps downstream video, thin 120 Hz input upstream."""

    name = "cloud_gaming"
    qos = INTERACTIVE
    FPS = 60.0
    INPUT_HZ = 120.0

    def run(self, fb, rng, duration_s):
        bps = 12e6
        frame_dt = 1.0 / self.FPS
        in_dt = 1.0 / self.INPUT_HZ
        t = 0.0
        t_in = 0.0
        while t < duration_s:
            while t_in < t:  # keep the input stream ahead in time order
                yield (t_in, UP, int(rng.integers(60, 110)))
                t_in += in_dt
            size = int(bps * frame_dt / 8 * rng.uniform(0.6, 1.6))  # I/P frame variation
            yield (t, DOWN, size)
            if fb.take_losses() > 0:
                bps = max(3e6, bps * 0.9)
            else:
                bps = min(15e6, bps * 1.005)
            t += frame_dt


class GameRealtime(App):
    """Native multiplayer: tiny symmetric packets at a fixed tick, plus state syncs."""

    name = "game_realtime"
    qos = INTERACTIVE
    TICK = 1.0 / 30.0
    SYNC_S = 5.0

    def run(self, fb, rng, duration_s):
        t = 0.0
        last_sync = 0.0
        while t < duration_s:
            yield (t, UP, int(rng.integers(70, 180)))
            yield (t, DOWN, int(rng.integers(120, 320)))
            if t - last_sync >= self.SYNC_S:
                last_sync = t
                yield (t, DOWN, int(rng.integers(2000, 9000)))
            t += self.TICK


class XrStream(App):
    """Held out as the 'emerging' class: 90 Hz sliced frames, 250 Hz pose uplink."""

    name = "xr_stream"
    qos = INTERACTIVE
    FPS = 90.0
    POSE_HZ = 250.0
    SLICES = 4

    def run(self, fb, rng, duration_s):
        bps = 25e6
        frame_dt = 1.0 / self.FPS
        pose_dt = 1.0 / self.POSE_HZ
        t = 0.0
        t_pose = 0.0
        while t < duration_s:
            while t_pose < t:
                yield (t_pose, UP, int(rng.integers(70, 120)))
                t_pose += pose_dt
            frame = bps * frame_dt / 8
            for s in range(self.SLICES):  # slices go out staggered inside the frame
                yield (t + s * frame_dt / self.SLICES / 2,
                       DOWN, int(frame / self.SLICES * rng.uniform(0.7, 1.3)))
            if fb.take_losses() > 0:
                bps = max(8e6, bps * 0.88)
            else:
                bps = min(30e6, bps * 1.004)
            t += frame_dt


# ----------------------------------------------------------------- elastic


class BulkDownload(App):
    """Greedy transfer with slow start and AIMD -- the classic TCP sawtooth."""

    name = "bulk_download"
    qos = BACKGROUND
    MSS = 1460

    def run(self, fb, rng, duration_s):
        cwnd, ssthresh = 10.0, 64.0
        t = 0.0
        while t < duration_s:
            n = max(1, int(cwnd))
            rtt = max(0.002, fb.rtt_s)
            # modern senders pace the window across the RTT rather than dumping
            # it; without this a large cwnd overruns any buffer instantly and
            # the flow spends its life in loss recovery
            spacing = rtt / n
            for i in range(n):
                yield (t + i * spacing, DOWN, self.MSS)
            t_ack = t + rtt
            yield (t_ack, UP, 60)  # delayed-ACK style feedback
            if fb.take_losses() > 0:
                ssthresh = max(2.0, cwnd / 2)
                cwnd = ssthresh
            elif cwnd < ssthresh:
                cwnd *= 2
            else:
                cwnd += 1
            cwnd = min(cwnd, 400.0)
            t = t_ack


class WebBrowse(App):
    """Page loads: a document, a burst of sub-resources, then a long think time."""

    name = "web_browse"
    qos = STREAMING

    def run(self, fb, rng, duration_s):
        t = 0.0
        while t < duration_s:
            yield (t, UP, int(rng.integers(400, 900)))
            t_doc = t + fb.rtt_s / 2 + rng.uniform(0.02, 0.12)
            doc_evs, t_end = paced(t_doc, DOWN, int(rng.integers(8_000, 60_000)),
                                   1.2 * fb.thr_down_bps)
            yield from doc_evs
            n_obj = int(rng.integers(6, 22))
            t_req = t_end + 0.005
            for i in range(n_obj):
                yield (t_req + i * 0.001, UP, int(rng.integers(300, 700)))
            # one HTTP/2 connection multiplexes the sub-resources, so on the wire
            # they arrive as a single paced stream rather than n independent bursts
            total = int(sum(rng.integers(1_500, 120_000) for _ in range(n_obj)))
            base = t_req + n_obj * 0.001 + fb.rtt_s / 2
            obj_evs, t_end = paced(base, DOWN, total, 1.2 * fb.thr_down_bps)
            yield from obj_evs
            t = t_end + rng.uniform(4.0, 20.0)  # user reads the page


class SshInteractive(App):
    """Human keystrokes: lognormal gaps, tiny packets, occasional command output."""

    name = "ssh_interactive"
    qos = INTERACTIVE

    def run(self, fb, rng, duration_s):
        t = 0.0
        since_cmd = 0.0
        while t < duration_s:
            gap = float(rng.lognormal(mean=np.log(0.14), sigma=0.85))
            gap = min(gap, 3.0)
            t += gap
            since_cmd += gap
            yield (t, UP, int(rng.integers(48, 96)))
            yield (t + fb.rtt_s, DOWN, int(rng.integers(48, 140)))  # echo
            if since_cmd > 8.0 and rng.random() < 0.35:  # ran a command
                since_cmd = 0.0
                evs, _ = paced(t + fb.rtt_s + 0.01, DOWN,
                               int(rng.integers(4_000, 90_000)), 1.2 * fb.thr_down_bps,
                               chunk=6_000)
                yield from evs


class IotTelemetry(App):
    """Periodic beacon.  Low rate, near-deterministic period, tiny payloads.

    PERIOD_S was originally 15.0 -- safe against the corpus builder's minimum
    duration (~24s) on average, but not reliably: a bad random phase offset
    combined with a lossy condition could still yield only 1 beacon (2
    packets), under the builder's 4-packet minimum, and silently drop that
    flow. Tightened once this exact failure mode was caught on the sibling
    class iot_telemetry_b (docs/adr/0011) and found to affect this class too.
    """

    name = "iot_telemetry"
    qos = BACKGROUND
    PERIOD_S = 8.0

    def run(self, fb, rng, duration_s):
        t = float(rng.uniform(0, self.PERIOD_S))
        while t < duration_s:
            yield (t, UP, int(rng.integers(90, 180)))
            yield (t + fb.rtt_s, DOWN, int(rng.integers(40, 80)))
            t += self.PERIOD_S * rng.uniform(0.93, 1.07)



# ----------------------------------------------------------------- confusable variants
#
# The original 10 classes were deliberately distinct archetypes -- useful for
# proving the pipeline works, but too easy: a GBDT on 21 flow statistics hit
# 99.8% in-distribution. The three classes below are close cousins of an
# existing class -- a second ABR streamer, a second video-call tool, a second
# cloud-gaming service -- differing only in the specific parameters a
# different vendor would choose (segment length, tick rate, frame rate). This
# is the "YouTube vs Netflix" pair the original problem statement asks for:
# same traffic family, different application, and both should sit closer to
# each other in embedding space than either does to gaming (tested directly
# in flowprism.eval.qos_cluster).


class DashVideoB(App):
    """A second ABR streamer: shorter segments, a different bitrate ladder."""

    name = "video_dash_b"
    qos = STREAMING
    LADDER = [0.25e6, 0.6e6, 1.2e6, 2.5e6, 4.5e6]
    SEGMENT_S = 2.0

    def run(self, fb, rng, duration_s):
        seg = self.SEGMENT_S
        rung = 1
        t = 0.0
        startup = 3
        while t < duration_s:
            yield (t, UP, int(rng.integers(350, 600)))
            nbytes = int(self.LADDER[rung] * seg / 8)
            t_srv = t + fb.rtt_s / 2 + rng.uniform(0.005, 0.03)
            evs, t_end = paced(t_srv, DOWN, nbytes, 1.3 * fb.thr_down_bps, chunk=9_000)
            yield from evs
            target = 0.7 * fb.thr_down_bps
            rung = max(0, max((i for i, b in enumerate(self.LADDER) if b <= target), default=0))
            if startup > 0:
                startup -= 1
                t = t_end
            else:
                t = max(t + seg, t_end)


class VideoCallB(App):
    """A second video-call tool: different tick rate and keyframe interval."""

    name = "video_call_b"
    qos = INTERACTIVE
    TICK = 0.033  # ~30 packets/s, vs VideoCall's 50
    KEYFRAME_S = 5.0

    def run(self, fb, rng, duration_s):
        down_bps, up_bps = 1.1e6, 0.7e6
        t = 0.0
        last_key = -self.KEYFRAME_S
        while t < duration_s:
            key = (t - last_key) >= self.KEYFRAME_S
            if key:
                last_key = t
            scale = 5.0 if key else 1.0
            d = int(down_bps * self.TICK / 8 * scale * rng.uniform(0.75, 1.25))
            u = int(up_bps * self.TICK / 8 * scale * rng.uniform(0.75, 1.25))
            yield (t, DOWN, d)
            yield (t, UP, u)
            if fb.take_losses() > 0:
                down_bps = max(0.15e6, down_bps * 0.85)
                up_bps = max(0.1e6, up_bps * 0.85)
            else:
                down_bps = min(1.8e6, down_bps * 1.01)
                up_bps = min(1.1e6, up_bps * 1.01)
            t += self.TICK * rng.uniform(0.95, 1.05)


class CloudGamingB(App):
    """A second cloud-gaming service: lower frame rate, different bitrate curve."""

    name = "cloud_gaming_b"
    qos = INTERACTIVE
    FPS = 30.0
    INPUT_HZ = 60.0

    def run(self, fb, rng, duration_s):
        bps = 8e6
        frame_dt = 1.0 / self.FPS
        in_dt = 1.0 / self.INPUT_HZ
        t = 0.0
        t_in = 0.0
        while t < duration_s:
            while t_in < t:
                yield (t_in, UP, int(rng.integers(60, 110)))
                t_in += in_dt
            size = int(bps * frame_dt / 8 * rng.uniform(0.6, 1.6))
            yield (t, DOWN, size)
            if fb.take_losses() > 0:
                bps = max(2e6, bps * 0.9)
            else:
                bps = min(10e6, bps * 1.005)
            t += frame_dt


class BulkDownloadB(App):
    """A second bulk transfer: a rate-limited CDN download rather than a raw
    greedy one -- gentler slow-start, capped window, no aggressive re-ramp."""

    name = "bulk_download_b"
    qos = BACKGROUND
    MSS = 1460
    CAP = 60.0  # much lower ceiling than BulkDownload's 400

    def run(self, fb, rng, duration_s):
        cwnd, ssthresh = 4.0, 24.0
        t = 0.0
        while t < duration_s:
            n = max(1, int(cwnd))
            rtt = max(0.002, fb.rtt_s)
            spacing = rtt / n
            for i in range(n):
                yield (t + i * spacing, DOWN, self.MSS)
            t_ack = t + rtt
            yield (t_ack, UP, 60)
            if fb.take_losses() > 0:
                ssthresh = max(2.0, cwnd / 2)
                cwnd = ssthresh
            elif cwnd < ssthresh:
                cwnd *= 1.5  # gentler slow start than BulkDownload's doubling
            else:
                cwnd += 0.5
            cwnd = min(cwnd, self.CAP)
            t = t_ack


class IotTelemetryB(App):
    """A second IoT device: a faster beacon than IotTelemetry's 15s -- a
    different device class (e.g. an environmental sensor polling more often
    than a presence sensor). Kept well under half the shortest flow duration
    the corpus builder uses (dataset.py scales duration down to 0.4x the
    target, i.e. as low as ~24s) so every generated flow reliably clears the
    4-packet minimum kept by the corpus builder -- a slower period was tried
    first and silently produced zero valid flows for this class."""

    name = "iot_telemetry_b"
    qos = BACKGROUND
    PERIOD_S = 4.0

    def run(self, fb, rng, duration_s):
        t = float(rng.uniform(0, self.PERIOD_S))
        while t < duration_s:
            yield (t, UP, int(rng.integers(90, 180)))
            yield (t + fb.rtt_s, DOWN, int(rng.integers(40, 80)))
            t += self.PERIOD_S * rng.uniform(0.93, 1.07)


class WebBrowseB(App):
    """A second browsing profile: a media-heavy single-page app -- fewer,
    much larger objects instead of many small ones."""

    name = "web_browse_b"
    qos = STREAMING

    def run(self, fb, rng, duration_s):
        t = 0.0
        while t < duration_s:
            yield (t, UP, int(rng.integers(400, 900)))
            t_doc = t + fb.rtt_s / 2 + rng.uniform(0.02, 0.12)
            doc_evs, t_end = paced(t_doc, DOWN, int(rng.integers(20_000, 90_000)),
                                   1.2 * fb.thr_down_bps)
            yield from doc_evs
            n_obj = int(rng.integers(2, 6))  # few objects, much larger each
            t_req = t_end + 0.005
            for i in range(n_obj):
                yield (t_req + i * 0.001, UP, int(rng.integers(300, 700)))
            total = int(sum(rng.integers(80_000, 900_000) for _ in range(n_obj)))
            base = t_req + n_obj * 0.001 + fb.rtt_s / 2
            obj_evs, t_end = paced(base, DOWN, total, 1.2 * fb.thr_down_bps)
            yield from obj_evs
            t = t_end + rng.uniform(4.0, 20.0)


class VoipCall(App):
    """Audio-only VoIP: near-CBR bidirectional, much lower bitrate than a
    video call, no keyframe bursts -- a genuinely distinct interactive
    archetype, not a parameter tweak of an existing one. Held out of
    training alongside xr_stream (see NOVEL_CLASSES): a second, different
    kind of "new" traffic for the open-set/few-shot tests."""

    name = "voip_call"
    qos = INTERACTIVE
    TICK = 0.02  # 50 packets/s, typical Opus framing

    def run(self, fb, rng, duration_s):
        down_bps, up_bps = 0.064e6, 0.064e6  # ~64 kbps each way, no keyframes
        t = 0.0
        while t < duration_s:
            d = int(down_bps * self.TICK / 8 * rng.uniform(0.85, 1.15))
            u = int(up_bps * self.TICK / 8 * rng.uniform(0.85, 1.15))
            yield (t, DOWN, max(20, d))
            yield (t, UP, max(20, u))
            if fb.take_losses() > 0:
                down_bps = max(0.024e6, down_bps * 0.9)
                up_bps = max(0.024e6, up_bps * 0.9)
            else:
                down_bps = min(0.096e6, down_bps * 1.01)
                up_bps = min(0.096e6, up_bps * 1.01)
            t += self.TICK * rng.uniform(0.95, 1.05)

APPS: list[type[App]] = [
    DashVideo, LiveStream, VideoCall, CloudGaming, GameRealtime,
    BulkDownload, WebBrowse, SshInteractive, IotTelemetry, XrStream,
]
# The confusable-sibling classes (DashVideoB, VideoCallB, CloudGamingB,
# BulkDownloadB, IotTelemetryB, WebBrowseB) and the second held-out class
# (VoipCall) remain defined above and importable directly -- they made
# classification meaningfully harder (65.7%/79.7% vs. this roster's ~88%+),
# which was the right call for proving condition-invariance rigorously but
# not for what this revision optimises for. Reverted to the original
# 10-class roster on request; see docs/adr/0011 and docs/adr/0012.
APP_BY_NAME = {a.name: a for a in APPS}

# xr_stream is held out of training everywhere; it is the open-set / few-shot class.
NOVEL_CLASSES = ["xr_stream"]
KNOWN_CLASSES = [a.name for a in APPS if a.name not in NOVEL_CLASSES]
QOS_OF = {a.name: a.qos for a in APPS}
