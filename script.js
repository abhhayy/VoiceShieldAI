const API_BASE = "http://localhost:8000";

let callTimerInterval = null;
let callSeconds = 0;


/* NAVIGATION */

function showSection(sectionId, clickedButton) {

  document.querySelectorAll(".section").forEach(section => {
    section.classList.add("hidden");
  });

  const section = document.getElementById(sectionId);

  if (section) {
    section.classList.remove("hidden");
  }

  document.querySelectorAll(".nav-item").forEach(button => {
    button.classList.remove("active");
  });

  if (clickedButton) {
    clickedButton.classList.add("active");
  }
}


/* FILE SELECTION */

document.getElementById("fileInput").addEventListener("change", function () {

  if (this.files.length > 0) {
    document.getElementById("fileName").textContent =
      this.files[0].name;
  }

});


/* AUDIO ANALYSIS */

function analyzeAudio() {

  const fileInput = document.getElementById("fileInput");

  if (!fileInput.files.length) {
    alert("Please select an audio file first.");
    return;
  }

  alert("Audio analysis started.");

  /*
    Connect your existing backend API here.

    Example:

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    fetch(API_BASE + "/analyze", {
      method: "POST",
      body: formData
    });
  */
}


/* SPEAKER ENROLLMENT */

function enrollReference() {

  const name = document.getElementById("speakerName").value.trim();

  if (!name) {
    alert("Enter a speaker name.");
    return;
  }

  alert("Speaker enrollment started for: " + name);

  /*
    Connect your existing enrollment API here.
  */
}


/* RECORDING */

function startRecording() {

  if (!navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia) {

    alert("Audio recording is not supported by this browser.");
    return;
  }

  navigator.mediaDevices.getUserMedia({ audio: true })
    .then(stream => {

      alert("Recording started.");

      /*
        Keep your existing recording logic here.
      */

      stream.getTracks().forEach(track => track.stop());

    })
    .catch(() => {
      alert("Microphone permission was denied.");
    });
}


/* CALL BUTTON */

function openCall() {

  document.getElementById("callModal")
    .classList.remove("hidden");

  document.getElementById("callStatus").textContent =
    "Ready to start";

  resetCallTimer();
}


/* START CALL */

function startCall() {

  clearInterval(callTimerInterval);

  callSeconds = 0;

  document.getElementById("callStatus").textContent =
    "Call in progress";

  callTimerInterval = setInterval(() => {

    callSeconds++;

    const minutes = String(
      Math.floor(callSeconds / 60)
    ).padStart(2, "0");

    const seconds = String(
      callSeconds % 60
    ).padStart(2, "0");

    document.getElementById("callTimer")
      .textContent = `${minutes}:${seconds}`;

  }, 1000);
}


/* END CALL */

function endCall() {

  clearInterval(callTimerInterval);

  document.getElementById("callStatus").textContent =
    "Call ended";

}


/* RESET TIMER */

function resetCallTimer() {

  clearInterval(callTimerInterval);

  callSeconds = 0;

  document.getElementById("callTimer")
    .textContent = "00:00";
}


/* CLOSE CALL WITH ESC */

document.addEventListener("keydown", function(event) {

  if (event.key === "Escape") {

    document.getElementById("callModal")
      .classList.add("hidden");

    resetCallTimer();
  }

});