import { createClassifier } from "./classifier.mjs";

const VISION_PACKAGE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304";
const TRACKER_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const HOLD_MS = 1500;
const RELEASE_MS = 250;
const MIN_CONFIDENCE = 0.74;
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
  [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const byId = (id) => document.getElementById(id);
const video = byId("video");
const viewfinder = byId("viewfinder");
const canvas = byId("landmarks");
const context = canvas.getContext("2d");
const transcript = byId("transcript");
const cameraButton = byId("camera-button");
const sampleButton = byId("sample-button");
let mode = "idle";
let session = 0;
let stream;
let animation;
let classify;
let modelRequest;
let trackerRequest;
let sampleRequest;
let samples;
let points;
let candidate;
let lastAccepted;
let missingSince;
let history = [];
let lastText = "";
let previousFrame = -1;

async function asset(name, type = "json") {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${name}.`);
  return response[type]();
}

function loadClassifier() {
  modelRequest ??= Promise.all([asset("model.json"), asset("weights.bin", "arrayBuffer")])
    .then(([metadata, weights]) => createClassifier(metadata, weights))
    .catch((error) => {
      modelRequest = undefined;
      throw error;
    });
  return modelRequest;
}

function loadTracker() {
  trackerRequest ??= (async () => {
    const { FilesetResolver, HandLandmarker } = await import(`${VISION_PACKAGE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${VISION_PACKAGE}/wasm`);
    return HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: TRACKER_MODEL, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.7,
      minTrackingConfidence: 0.5,
    });
  })().catch((error) => {
    trackerRequest = undefined;
    throw error;
  });
  return trackerRequest;
}

function loadSamples() {
  sampleRequest ??= asset("samples.json").catch((error) => {
    sampleRequest = undefined;
    throw error;
  });
  return sampleRequest;
}

function setMode(next, label, caption) {
  mode = next;
  byId("feed-state").dataset.mode = next;
  byId("feed-label").textContent = label;
  viewfinder.dataset.mode = next;
  byId("view-caption").textContent = caption;
  video.hidden = next !== "live";
}

function note(message, error = false) {
  const element = byId("camera-note");
  element.textContent = message;
  element.toggleAttribute("data-error", error);
}

function prediction(result, progress, label, hint) {
  const letter = byId("letter");
  const word = result?.label === "space" ? "Space" : result?.label;
  letter.textContent = word ?? "—";
  letter.toggleAttribute("data-space", word === "Space");
  byId("confidence").textContent = result ? `${Math.round(result.confidence * 100)}%` : "—";
  byId("prediction-mode").textContent = label;
  byId("prediction-hint").textContent = hint;
  const percent = Math.round(progress * 100);
  byId("hold-fill").style.width = `${percent}%`;
  byId("hold-track").setAttribute("aria-valuenow", percent);
}

function draw() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * pixelRatio);
  const pixelHeight = Math.round(height * pixelRatio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!points?.length) return;

  let projected;
  if (mode === "live" && video.videoWidth && video.videoHeight) {
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    const imageWidth = video.videoWidth * scale;
    const imageHeight = video.videoHeight * scale;
    projected = points.map(([x, y]) => [
      (width - imageWidth) / 2 + (1 - x) * imageWidth,
      (height - imageHeight) / 2 + y * imageHeight,
    ]);
  } else {
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    const left = Math.min(...xs);
    const right = Math.max(...xs);
    const top = Math.min(...ys);
    const bottom = Math.max(...ys);
    const scale = Math.min(width * 0.51 / (right - left), height * 0.65 / (bottom - top));
    projected = points.map(([x, y]) => [
      width / 2 + (x - (left + right) / 2) * scale,
      height * 0.47 + (y - (top + bottom) / 2) * scale,
    ]);
  }
  context.lineWidth = mode === "live" ? 2 : 1.6;
  context.strokeStyle = "#c9e48bc9";
  context.beginPath();
  for (const [start, end] of HAND_CONNECTIONS) {
    context.moveTo(...projected[start]);
    context.lineTo(...projected[end]);
  }
  context.stroke();
  projected.forEach(([x, y], index) => {
    const tip = index > 0 && index % 4 === 0;
    context.beginPath();
    context.arc(x, y, tip ? 5 : 3, 0, Math.PI * 2);
    context.fillStyle = tip ? "#e2f5a1" : "#b3cb7f";
    context.fill();
  });
}

function showPoints(next) {
  points = next;
  draw();
}

function refreshTranscript() {
  const text = transcript.value;
  const letters = (text.match(/\p{L}/gu) ?? []).length;
  byId("count").textContent = `${letters} ${letters === 1 ? "letter" : "letters"}`;
  byId("space").disabled = !text || /\s$/.test(text);
  byId("undo").disabled = !history.length;
  byId("clear").disabled = !text;
  byId("copy").disabled = !text.trim();
  byId("speak").disabled = !text.trim() || !("speechSynthesis" in window);
}

function changeTranscript(value) {
  if (value === transcript.value) return;
  history.push(transcript.value);
  transcript.value = value;
  lastText = value;
  refreshTranscript();
}

function append(label) {
  const value = transcript.value;
  if (label === "space" && (!value || /\s$/.test(value))) return;
  changeTranscript(value + (label === "space" ? " " : label));
  byId("announcement").textContent = `${label === "space" ? "Space" : label} added.`;
}

function resetSession(message = "Use one hand in even lighting.", error = false) {
  session += 1;
  cancelAnimationFrame(animation);
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
  candidate = undefined;
  missingSince = undefined;
  lastAccepted = undefined;
  previousFrame = -1;
  byId("camera-label").textContent = "Start camera";
  byId("sample-label").textContent = "Try a sample";
  setMode("idle", "Off", "Landmark preview");
  showPoints(samples?.B);
  prediction(null, 0, "Waiting", "Hold a steady sign to add a letter.");
  note(message, error);
}

function infer(landmarks, now) {
  if (!landmarks?.length) {
    showPoints(undefined);
    candidate = undefined;
    missingSince ??= now;
    if (now - missingSince >= RELEASE_MS) lastAccepted = undefined;
    prediction(null, 0, "Searching", "Bring one hand into view.");
    return;
  }
  missingSince = undefined;
  const coordinates = landmarks.map(({ x, y }) => [x, y]);
  showPoints(coordinates);
  const result = classify(coordinates.flat());
  if (result.confidence < MIN_CONFIDENCE) {
    candidate = undefined;
    prediction(result, 0, "Uncertain", "Hold your hand steady or adjust its position.");
    return;
  }
  if (result.label === lastAccepted) {
    candidate = undefined;
    prediction(result, 1, "Added", "Change signs or lower your hand to repeat.");
    return;
  }
  if (candidate?.label !== result.label) candidate = { label: result.label, start: now };
  const progress = Math.min(1, (now - candidate.start) / HOLD_MS);
  if (progress === 1) {
    append(result.label);
    lastAccepted = result.label;
    candidate = undefined;
    prediction(result, 1, "Added", "Change signs or lower your hand to repeat.");
    return;
  }
  prediction(result, progress, "Hold", "Keep this sign steady to add it.");
}

function trackFrames(tracker, currentSession) {
  let previousInference = -Infinity;
  function frame(now) {
    if (currentSession !== session || mode !== "live") return;
    try {
      if (video.readyState >= 2 && video.currentTime !== previousFrame && now - previousInference >= 60) {
        previousFrame = video.currentTime;
        previousInference = now;
        infer(tracker.detectForVideo(video, now).landmarks[0], now);
      }
      animation = requestAnimationFrame(frame);
    } catch (error) {
      console.error(error);
      resetSession("Hand tracking stopped. Restart the camera or try the sample.", true);
    }
  }
  animation = requestAnimationFrame(frame);
}

async function startCamera() {
  resetSession();
  const currentSession = session;
  if (!navigator.mediaDevices?.getUserMedia) {
    note("Camera access requires HTTPS or localhost and a supported browser. The sample is available.", true);
    return;
  }
  setMode("loading", "Starting", "Camera setup");
  byId("camera-label").textContent = "Cancel camera";
  note("Allow camera access when your browser asks.");

  try {
    const requestedStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    if (session !== currentSession) {
      requestedStream.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = requestedStream;
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      if (session === currentSession) resetSession("The camera disconnected. Restart it or try the sample.", true);
    });
    note("Loading the hand tracker and classifier…");
    const [classifier, tracker] = await Promise.all([loadClassifier(), loadTracker()]);
    if (session !== currentSession) return;
    classify = classifier;
    video.srcObject = stream;
    setMode("live", "Live", "Camera input");
    await video.play();
    if (session !== currentSession) return;
    byId("camera-label").textContent = "Stop camera";
    note("Use one hand in even lighting. Lower it to repeat a letter.");
    prediction(null, 0, "Searching", "Bring one hand into view.");
    trackFrames(tracker, currentSession);
  } catch (error) {
    if (session !== currentSession) return;
    const messages = {
      NotAllowedError: "Camera access was denied. Allow it in your browser or try the sample.",
      NotFoundError: "No camera was found. Connect one or try the sample.",
      NotReadableError: "The camera is unavailable. Close other apps using it or try the sample.",
    };
    console.error(error);
    resetSession(messages[error.name] ?? "Could not start recognition. Check your connection and try again.", true);
  }
}

async function startSample() {
  resetSession();
  const currentSession = session;
  setMode("sample", "Sample", "Recorded landmarks");
  byId("sample-label").textContent = "Stop sample";
  note("Loading the sample…");
  try {
    const [classifier, examples] = await Promise.all([loadClassifier(), loadSamples()]);
    if (session !== currentSession) return;
    samples = examples;
    note("This sample spells HELLO using recorded hand landmarks.");
    const sequence = "HELLO";
    const duration = 850;
    let index = 0;
    function showLetter(start) {
      if (session !== currentSession) return;
      const example = samples[sequence[index]];
      const result = classifier(example.flat());
      showPoints(example);
      let added = false;
      function frame(now) {
        if (session !== currentSession) return;
        const elapsed = now - start;
        const progress = Math.min(1, elapsed / (duration * 0.8));
        if (progress === 1 && !added) {
          append(result.label);
          added = true;
        }
        prediction(result, progress, added ? "Added" : "Sample", `Sample letter ${index + 1} of ${sequence.length}.`);
        if (elapsed < duration) {
          animation = requestAnimationFrame(frame);
        } else if (index + 1 < sequence.length) {
          index += 1;
          animation = requestAnimationFrame(showLetter);
        } else {
          setMode("complete", "Sample", "Recorded landmarks");
          byId("sample-label").textContent = "Replay sample";
          note("Sample complete. Try your own signs with the camera.");
        }
      }
      animation = requestAnimationFrame(frame);
    }
    animation = requestAnimationFrame(showLetter);
  } catch (error) {
    if (session !== currentSession) return;
    console.error(error);
    resetSession("Could not load the sample. Check your connection and try again.", true);
  }
}

cameraButton.addEventListener("click", () => {
  if (mode === "live" || mode === "loading") resetSession();
  else startCamera();
});
sampleButton.addEventListener("click", () => {
  if (mode === "sample") resetSession();
  else startSample();
});
transcript.addEventListener("input", () => {
  history.push(lastText);
  lastText = transcript.value;
  refreshTranscript();
});
byId("space").addEventListener("click", () => append("space"));
byId("undo").addEventListener("click", () => {
  if (!history.length) return;
  transcript.value = history.pop();
  lastText = transcript.value;
  refreshTranscript();
});
byId("clear").addEventListener("click", () => changeTranscript(""));
byId("speak").addEventListener("click", () => {
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(transcript.value.trim());
  utterance.lang = "en";
  speechSynthesis.speak(utterance);
});
let copyFeedback;
byId("copy").addEventListener("click", async () => {
  const button = byId("copy");
  clearTimeout(copyFeedback);
  try {
    await navigator.clipboard.writeText(transcript.value);
    button.textContent = "Copied";
    byId("announcement").textContent = "Transcript copied.";
  } catch {
    transcript.select();
    button.textContent = "Text selected";
    byId("announcement").textContent = "Use your browser’s copy shortcut to copy the selected text.";
  }
  copyFeedback = setTimeout(() => { button.textContent = "Copy text"; }, 1500);
});
new ResizeObserver(draw).observe(viewfinder);
window.addEventListener("pagehide", () => resetSession());
loadSamples().then((examples) => {
  samples = examples;
  if (mode === "idle") showPoints(samples.B);
}).catch(console.warn);
refreshTranscript();
