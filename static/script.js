// ================== SOCKET ==================
var socket = io.connect('http://127.0.0.1:5000/');

// ================== Global Variables ==================
let sentenceMode = false;
let autoSpeakMode = false;

let finalSentence = "";

let consecutiveWordsSentence = [];
let wordCounterSentence = 0;

let consecutiveWordsAuto = [];
let wordCounterAuto = 0;


// ================== TERMINAL ==================
function appendToTerminal(message) {
    var terminal = document.getElementById("terminal");
    var p = document.createElement("p");
    p.innerHTML = `<table class="table table-striped text-center" style="border: none;">
                    <tr class="row">
                        <td class="col-md-6" style="color: #01ECEC; border: none;">${message[0]}</td>
                        <td class="col-md-6" style="color: #01ECEC; border: none;">${message[1]}</td>
                    </tr>
                </table>`;
    terminal.appendChild(p);
    terminal.scrollTop = terminal.scrollHeight;

    // Jalankan sesuai mode
    if (sentenceMode) handleSentenceMode(message[0]);
    if (autoSpeakMode) handleAutoSpeak(message[0]);
}

// Update Terminal dari server
socket.on("label", (data) => {
    appendToTerminal(data);
});


// ================== SENTENCE MODE ==================
function handleSentenceMode(word) {
    if (consecutiveWordsSentence.length === 0 || consecutiveWordsSentence[consecutiveWordsSentence.length - 1] === word) {
        consecutiveWordsSentence.push(word);
        wordCounterSentence++;
    } else {
        consecutiveWordsSentence = [word];
        wordCounterSentence = 1;
    }

    // Jika 3 deteksi sama → tambahkan ke kalimat
    if (wordCounterSentence >= 3 && word !== "G") {
        finalSentence += (finalSentence.length > 0 ? " " : "") + consecutiveWordsSentence[0];
        document.getElementById("finalSentencePara").innerText = finalSentence;

        // Simpan text agar bisa diputar manual lewat tombol Play Audio
        document.getElementById("ttsAudio").setAttribute("data-text", finalSentence);

        // Reset
        consecutiveWordsSentence = [];
        wordCounterSentence = 0;
    }
}

function playTTS() {
    let text = document.getElementById("ttsAudio").getAttribute("data-text") || "";
    if (text.trim() === "") {
        alert("Belum ada kalimat untuk dibacakan!");
        return;
    }

    const audioElement = document.getElementById("ttsAudio");
    audioElement.src = `/tts?text=${encodeURIComponent(text)}`;
    audioElement.style.display = "block";
    audioElement.play()
        .then(() => console.log("Playing TTS (Sentence Mode):", text))
        .catch(err => console.error("TTS Error:", err));
}


// ================== AUTO SPEAK MODE ==================
function handleAutoSpeak(word) {
    if (consecutiveWordsAuto.length === 0 || consecutiveWordsAuto[consecutiveWordsAuto.length - 1] === word) {
        consecutiveWordsAuto.push(word);
        wordCounterAuto++;
    } else {
        consecutiveWordsAuto = [word];
        wordCounterAuto = 1;
    }

    // Jika 3 deteksi sama → langsung bicara
    if (wordCounterAuto >= 3) {
        playDirectTTS(consecutiveWordsAuto[0]);
        consecutiveWordsAuto = [];
        wordCounterAuto = 0;
    }
}

function playDirectTTS(word) {
    const audioElement = new Audio(`/tts?text=${encodeURIComponent(word)}`);
    audioElement.play()
        .then(() => console.log("Auto Speak:", word))
        .catch(err => console.error("TTS Error:", err));
}


// ================== TOGGLE SWITCHES ==================
function toggleSentenceMode() {
    sentenceMode = !sentenceMode;
    console.log("Sentence Mode:", sentenceMode);
}

function toggleAutoSpeak() {
    autoSpeakMode = !autoSpeakMode;
    console.log("Auto Speak Mode:", autoSpeakMode);
}

function toggleHSwitch() {
    var switchIsOn = $("#flip-horizontal").is(":checked");
    $.getJSON("/request_flipH_switch", function () {
        console.log("Flip Switch:", switchIsOn ? "ON" : "OFF");
    });
}

function toggleDetSwitch() {
    var switchIsOn = $("#run_detection").is(":checked");
    $.getJSON("/request_run_model_switch", function () {
        console.log("Detection Switch:", switchIsOn ? "ON" : "OFF");
    });
}

function toggleOffSwitch() {
    var switchIsOn = $("#turn_off").is(":checked");
    $.getJSON("/request_preview_switch", function () {
        console.log("Camera Switch:", switchIsOn ? "ON" : "OFF");
    });
}

function startCamera() {
    var url = '0';
    $('#urlForm').attr('action', '/index'); 
    $('#urlForm').attr('method', 'POST'); 
    $('#urlForm').find('#url').val(url);
    $('#urlForm').submit();
}

function stopProcess(message) {
    console.log("Stop BUTTON");
    const terminalData = document.getElementById('terminal').innerHTML;
    document.getElementById('terminal').innerHTML = terminalData + "<br><br><center>" + message + "</center><br><br>";
    fetch('/stop_process')
        .then(response => response.text())
        .then(message => {
            console.log(message);
            // Redirect to homepage after stopping the process
            window.location.href = '/';
        })
        .catch(error => console.error(error));
}