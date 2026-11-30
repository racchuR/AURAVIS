const video = document.getElementById("camera");
const canvas = document.getElementById("captureCanvas");
let stream = null;
let timer = null;
let busy = false;

document.getElementById("startButton").addEventListener("click", startCamera);
document.getElementById("stopButton").addEventListener("click", stopCamera);
document.getElementById("refreshHistory").addEventListener("click", loadHistory);

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
    video.srcObject = stream;
    document.getElementById("cameraStatus").textContent = "LIVE";
    document.getElementById("startButton").disabled = true;
    document.getElementById("stopButton").disabled = false;
    timer = setInterval(sendFrame, 2500);
  } catch (error) {
    document.getElementById("cameraMessage").textContent = "Camera error: " + error.message;
  }
}

function stopCamera() {
  if (timer) clearInterval(timer);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  document.getElementById("cameraStatus").textContent = "OFFLINE";
  document.getElementById("startButton").disabled = false;
  document.getElementById("stopButton").disabled = true;
}

async function sendFrame() {
  if (!stream || busy || !video.videoWidth) return;
  busy = true;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  try {
    const response = await fetch("/api/analyze", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({image:canvas.toDataURL("image/jpeg", 0.8)})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    showResults(data);
    loadHistory();
  } catch (error) {
    document.getElementById("cameraMessage").textContent = "Analysis error: " + error.message;
  } finally { busy = false; }
}

function showResults(data) {
  document.getElementById("emotion").textContent = data.emotion.label;
  document.getElementById("emotionConfidence").textContent = "Confidence: " + data.emotion.confidence + "%";
  document.getElementById("activity").textContent = data.activity.label;
  document.getElementById("activityConfidence").textContent = "Confidence: " + data.activity.confidence + "%";
  const names = data.objects.map(item => item.name);
  document.getElementById("objects").textContent = names.length ? names.join(", ") : "None";
  document.getElementById("objectCount").textContent = names.length + " objects";
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history");
    const records = await response.json();
    const body = document.getElementById("historyBody");
    body.innerHTML = "";
    if (!records.length) {
      body.innerHTML = '<tr><td colspan="4">No records yet.</td></tr>';
      return;
    }
    records.forEach(item => {
      const row = document.createElement("tr");
      [item.time, item.emotion, item.activity, item.objects].forEach(value => {
        const cell = document.createElement("td");
        cell.textContent = value || "-";
        row.appendChild(cell);
      });
      body.appendChild(row);
    });
  } catch (error) { console.log(error); }
}
loadHistory();
