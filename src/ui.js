// What happens when a piece lands: a "clack", a small shake of the board, the winning line lighting up and,
// if you won, confetti. The app calls c4.land(...) each time it draws the board with a falling piece.
window.c4 = window.c4 || {};

// The clack is made with the Web Audio API, so no sound file is needed: a very short burst of noise (the click of
// plastic on plastic) plus a low thud that drops in pitch.
c4.clack = function (strength) {
  try {
    c4.audio = c4.audio || new (window.AudioContext || window.webkitAudioContext)();
    const audio = c4.audio;
    audio.resume();
    const t = audio.currentTime;
    const noise = audio.createBuffer(1, audio.sampleRate * 0.06, audio.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / data.length, 3);
    const click = audio.createBufferSource();
    click.buffer = noise;
    const band = audio.createBiquadFilter();
    band.type = "bandpass";
    band.frequency.value = 1800;
    band.Q.value = 1.2;
    const clickGain = audio.createGain();
    clickGain.gain.value = 0.9 * strength;
    click.connect(band).connect(clickGain).connect(audio.destination);
    click.start(t);

    const thud = audio.createOscillator();
    thud.frequency.setValueAtTime(180, t);
    thud.frequency.exponentialRampToValueAtTime(70, t + 0.08);
    const thudGain = audio.createGain();
    thudGain.gain.setValueAtTime(0.5 * strength, t);
    thudGain.gain.exponentialRampToValueAtTime(0.001, t + 0.1);
    thud.connect(thudGain).connect(audio.destination);
    thud.start(t);
    thud.stop(t + 0.12);
  } catch (error) {
    // No sound (an old browser, or no click on the page yet). The game still works.
  }
};

c4.confetti = function () {
  const colours = ["#e23b3b", "#f5c518", "#1f5fd1", "#ffffff"];
  for (let i = 0; i < 60; i++) {
    const bit = document.createElement("div");
    bit.className = "c4-confetti";
    bit.style.left = Math.random() * 100 + "vw";
    bit.style.background = colours[i % colours.length];
    bit.style.animationDuration = 1.6 + Math.random() * 1.6 + "s";
    bit.style.animationDelay = Math.random() * 0.4 + "s";
    document.body.appendChild(bit);
    setTimeout(() => bit.remove(), 3600);
  }
};

c4.land = function (boardId, fallSeconds, strength, celebrate) {
  setTimeout(() => {
    const board = document.getElementById(boardId);
    if (!board) return; // the board was redrawn in the meantime
    c4.clack(strength);
    board.classList.add("shake");
    board.querySelectorAll("[data-win]").forEach((piece) => piece.classList.add("win"));
    if (celebrate) c4.confetti();
  }, fallSeconds * 1000);
};
