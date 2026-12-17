/**
 * Browser MediaRecorder wrapper with live level metering and WAV conversion.
 */
(function () {
  function encodeWavFromAudioBuffer(audioBuffer) {
    const numChannels = 1;
    const sampleRate = audioBuffer.sampleRate;
    const channelData =
      audioBuffer.numberOfChannels > 1
        ? mixToMono(audioBuffer)
        : audioBuffer.getChannelData(0);

    const buffer = new ArrayBuffer(44 + channelData.length * 2);
    const view = new DataView(buffer);

    function writeString(offset, str) {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + channelData.length * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * 2, true);
    view.setUint16(32, numChannels * 2, true);
    view.setUint16(34, 16, true); // 16-bit
    writeString(36, "data");
    view.setUint32(40, channelData.length * 2, true);

    let offset = 44;
    for (let i = 0; i < channelData.length; i++) {
      const s = Math.max(-1, Math.min(1, channelData[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }

    return new Blob([view], { type: "audio/wav" });
  }

  function mixToMono(audioBuffer) {
    const length = audioBuffer.length;
    const mono = new Float32Array(length);
    const chCount = audioBuffer.numberOfChannels;
    for (let ch = 0; ch < chCount; ch++) {
      const data = audioBuffer.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        mono[i] += data[i] / chCount;
      }
    }
    return mono;
  }

  async function convertBlobToWavIfPossible(rawBlob) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      return { blob: rawBlob, ext: guessExtension(rawBlob.type) };
    }

    const ctx = new AudioCtx();
    try {
      const arrBuf = await rawBlob.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arrBuf);
      const wavBlob = encodeWavFromAudioBuffer(decoded);
      return { blob: wavBlob, ext: ".wav" };
    } catch (_err) {
      return { blob: rawBlob, ext: guessExtension(rawBlob.type) };
    } finally {
      if (typeof ctx.close === "function") {
        ctx.close().catch(() => {});
      }
    }
  }

  function guessExtension(mimeType) {
    const lower = (mimeType || "").toLowerCase();
    if (lower.includes("webm")) return ".webm";
    if (lower.includes("ogg")) return ".ogg";
    if (lower.includes("mp4") || lower.includes("m4a")) return ".m4a";
    return ".wav";
  }

  class EchoAudioRecorder {
    constructor() {
      this.mediaRecorder = null;
      this.stream = null;
      this.chunks = [];
      this.audioContext = null;
      this.analyser = null;
      this.meterRaf = null;
      this.timerInterval = null;
      this.startedAt = 0;
    }

    static isSupported() {
      return Boolean(
        navigator.mediaDevices &&
          navigator.mediaDevices.getUserMedia &&
          typeof window.MediaRecorder !== "undefined"
      );
    }

    async start({ onTick, onLevel }) {
      if (!EchoAudioRecorder.isSupported()) {
        throw new Error("Audio recording is not supported in this browser. Please upload an audio file instead.");
      }

      this.cleanup();
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this.chunks = [];

      const mimeCandidates = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/ogg;codecs=opus",
        "audio/mp4",
      ];
      const supportedMime = mimeCandidates.find(
        (m) => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m)
      );

      this.mediaRecorder = supportedMime
        ? new MediaRecorder(this.stream, { mimeType: supportedMime })
        : new MediaRecorder(this.stream);

      this.mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          this.chunks.push(event.data);
        }
      };

      // Setup optional input level meter
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx && onLevel) {
        try {
          this.audioContext = new AudioCtx();
          const source = this.audioContext.createMediaStreamSource(this.stream);
          this.analyser = this.audioContext.createAnalyser();
          this.analyser.fftSize = 256;
          source.connect(this.analyser);
          const dataArr = new Uint8Array(this.analyser.frequencyBinCount);

          const pump = () => {
            if (!this.analyser) return;
            this.analyser.getByteTimeDomainData(dataArr);
            let sum = 0;
            for (let i = 0; i < dataArr.length; i++) {
              const v = (dataArr[i] - 128) / 128;
              sum += v * v;
            }
            const rms = Math.sqrt(sum / dataArr.length);
            onLevel(Math.min(100, Math.round(rms * 260)));
            this.meterRaf = requestAnimationFrame(pump);
          };
          this.meterRaf = requestAnimationFrame(pump);
        } catch (_e) {
          // Non-fatal if AudioContext metering fails
        }
      }

      this.startedAt = Date.now();
      this.mediaRecorder.start(250);

      if (onTick) {
        this.timerInterval = setInterval(() => {
          const elapsedSec = (Date.now() - this.startedAt) / 1000;
          onTick(elapsedSec);
        }, 200);
      }
    }

    stop() {
      return new Promise((resolve, reject) => {
        if (!this.mediaRecorder) {
          reject(new Error("Recorder is not active."));
          return;
        }

        const recorder = this.mediaRecorder;
        recorder.onstop = async () => {
          try {
            const rawBlob = new Blob(this.chunks, {
              type: recorder.mimeType || "audio/webm",
            });
            const durationSec = (Date.now() - this.startedAt) / 1000;
            this.cleanup();
            const converted = await convertBlobToWavIfPossible(rawBlob);
            resolve({
              blob: converted.blob,
              filename: `echocare-recording${converted.ext}`,
              durationSec,
            });
          } catch (err) {
            this.cleanup();
            reject(err);
          }
        };

        recorder.onerror = (event) => {
          this.cleanup();
          reject(event.error || new Error("Recording error occurred."));
        };

        if (recorder.state !== "inactive") {
          recorder.stop();
        }
      });
    }

    cleanup() {
      if (this.meterRaf) {
        cancelAnimationFrame(this.meterRaf);
        this.meterRaf = null;
      }
      if (this.timerInterval) {
        clearInterval(this.timerInterval);
        this.timerInterval = null;
      }
      if (this.audioContext && typeof this.audioContext.close === "function") {
        this.audioContext.close().catch(() => {});
        this.audioContext = null;
      }
      this.analyser = null;
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
    }
  }

  window.EchoAudioRecorder = EchoAudioRecorder;
})();
