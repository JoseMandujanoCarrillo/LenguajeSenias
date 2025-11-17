const demosSection = document.getElementById("demos");

async function main() {
  const video = document.getElementById("video");
  const canvas = document.getElementById("output");
  const ctx = canvas.getContext("2d");

  // Iniciar cámara
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;

  // Load the hand landmarker
  const handLandmarker = await window.HandLandmarker.createFromOptions(
    window.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    ),
    {
      baseOptions: {
        modelAssetPath: "./hand_landmarker.task",
      },
      numHands: 2,
    }
  );

  async function predict() {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Detectar manos y dibujar puntos
    const results = await handLandmarker.detect(video);
    if (results.landmarks) {
      for (const hand of results.landmarks) {
        for (const point of hand) {
          ctx.fillStyle = "red";
          ctx.beginPath();
          ctx.arc(point.x * canvas.width, point.y * canvas.height, 5, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }

    requestAnimationFrame(predict);
  }

  predict();
}

main();
