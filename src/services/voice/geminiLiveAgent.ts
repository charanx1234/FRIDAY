import {
  ActivityHandling,
  EndSensitivity,
  GoogleGenAI,
  Modality,
  StartSensitivity,
  type LiveConnectConfig,
  type LiveServerMessage,
  type Session,
} from '@google/genai';
import { settingsStore } from '../storage/settingsStore';
import { DEFAULT_GEMINI_VOICE } from './neuralVoice';

/**
 * Default Gemini Live API model (`v1beta`).
 * `gemini-4-live` is the current unified low-latency & reasoning Live model
 * (superseding legacy `gemini-live-1` / `gemini-3.8-live`).
 * Override with `GEMINI_LIVE_MODEL` in `.env` if needed.
 */
export const DEFAULT_GEMINI_LIVE_MODEL = 'gemini-4-live';
export const DEFAULT_GEMINI_LIVE_LANGUAGE = 'en-US';

export interface GeminiLiveVoiceOptions {
  /** Overrides `GEMINI_LIVE_MODEL` env var and `DEFAULT_GEMINI_LIVE_MODEL`. */
  model?: string;
  /** Overrides `GEMINI_VOICE_NAME` env var and `"Erinome"`. */
  voiceName?: string;
  /** BCP-47 locale code (e.g. `en-US`, `en-GB`, `en-IN`, `hi-IN`, `te-IN`). */
  languageCode?: string;
  /** Describes what this voice agent does (defaults to FRIDAY desktop assistant). */
  agentPurpose?: string;
  /** Custom spoken-conversation system instruction override. */
  systemInstruction?: string;
  /** Enable automatic server-side VAD and barge-in interruptions (default: true). */
  enableBargeIn?: boolean;
  /** Silence duration (ms) before the server commits end-of-speech (default: 600). */
  silenceDurationMs?: number;
  /** Explicit API key override; defaults to `GEMINI_API_KEY` from env/settingsStore. */
  apiKey?: string;
}

export interface GeminiLiveCallbacks {
  onOpen?: () => void;
  /** 24 kHz, 16-bit little-endian, mono PCM audio chunk (base64). */
  onAudioChunk?: (base64Pcm: string, mimeType: string) => void;
  onInputTranscript?: (text: string) => void;
  onOutputTranscript?: (text: string) => void;
  /** Fired when server VAD detects user barge-in; immediately stop playback and clear audio queue. */
  onInterrupted?: () => void;
  onTurnComplete?: () => void;
  onGoAway?: (timeLeft?: string) => void;
  onError?: (error: unknown) => void;
  onClose?: (event: { code?: number; reason?: string }) => void;
}

export function getGeminiLiveModel(): string {
  return process.env.GEMINI_LIVE_MODEL?.trim() || DEFAULT_GEMINI_LIVE_MODEL;
}

export function getGeminiLiveVoice(): string {
  return process.env.GEMINI_VOICE_NAME?.trim() || DEFAULT_GEMINI_VOICE;
}

export function getGeminiLiveLanguage(): string {
  return (
    process.env.GEMINI_VOICE_LANGUAGE?.trim() ||
    DEFAULT_GEMINI_LIVE_LANGUAGE
  );
}

/**
 * Builds a concise system instruction tailored for natural spoken conversation
 * using Google's "Erinome" HD voice (clear, friendly female voice).
 */
export function buildSpokenSystemInstruction(options: {
  agentPurpose?: string;
  languageCode?: string;
} = {}): string {
  const purpose =
    options.agentPurpose?.trim() ||
    'FRIDAY, a personal Windows desktop AI assistant helping with everyday tasks, coding, quick research, reminders, notes, and natural conversation';
  const languageCode = options.languageCode?.trim() || getGeminiLiveLanguage();

  return [
    `You are ${purpose}.`,
    `Primary language/locale: ${languageCode}. Match the user's language naturally if they switch.`,
    'SPEAKING STYLE (VOICE ONLY):',
    '- Speak clearly, warmly, and naturally in a calm, friendly, articulate tone.',
    '- Keep replies short and conversational: usually one to three short sentences.',
    '- Never read markdown symbols, bullet points, numbered lists, code fences, or raw URLs aloud.',
    '- Use contractions and plain spoken English (or the user’s language) instead of formal help-desk scripts.',
    '- Pause naturally and let the user interrupt you at any time. If interrupted, stop your previous thought immediately and respond to what they just said.',
    '- Do not open with filler phrases like "Certainly", "Of course", or "That is a great question". Start directly with the helpful answer.',
    '- Be honest when you are unsure or cannot complete an action. Never claim you ran a tool or saved data unless confirmed.',
  ].join('\n');
}

/**
 * Builds the `LiveConnectConfig` configured for the "Erinome" HD voice,
 * bidirectional audio, transcripts, and server VAD barge-in interruptions.
 */
export function buildGeminiLiveConfig(
  options: GeminiLiveVoiceOptions = {}
): LiveConnectConfig {
  const voiceName = options.voiceName?.trim() || getGeminiLiveVoice();
  const languageCode = options.languageCode?.trim() || getGeminiLiveLanguage();
  const enableBargeIn = options.enableBargeIn !== false;
  const silenceDurationMs = options.silenceDurationMs ?? 600;
  const instructionText =
    options.systemInstruction?.trim() ||
    buildSpokenSystemInstruction({
      agentPurpose: options.agentPurpose,
      languageCode,
    });

  return {
    responseModalities: [Modality.AUDIO],
    speechConfig: {
      voiceConfig: {
        prebuiltVoiceConfig: {
          voiceName,
        },
      },
      languageCode,
    },
    systemInstruction: {
      parts: [{ text: instructionText }],
    },
    inputAudioTranscription: {},
    outputAudioTranscription: {},
    realtimeInputConfig: {
      automaticActivityDetection: {
        disabled: false,
        startOfSpeechSensitivity: StartSensitivity.START_SENSITIVITY_HIGH,
        endOfSpeechSensitivity: EndSensitivity.END_SENSITIVITY_HIGH,
        silenceDurationMs,
      },
      activityHandling: enableBargeIn
        ? ActivityHandling.START_OF_ACTIVITY_INTERRUPTS
        : ActivityHandling.NO_INTERRUPTION,
    },
  };
}

/**
 * Resolves the Gemini API key strictly from environment variables / settings store.
 * Never hardcode API keys in source code.
 */
export function resolveGeminiApiKey(explicit?: string): string {
  const key = (
    explicit ||
    process.env.GEMINI_API_KEY ||
    settingsStore.getRawApiKey() ||
    ''
  ).trim();

  if (!key) {
    throw new Error(
      'Missing GEMINI_API_KEY. Set GEMINI_API_KEY in your environment or .env file before starting the Gemini Live voice agent.'
    );
  }
  return key;
}

/**
 * Real-time Gemini Live API voice session powered by `@google/genai` (`v1beta`)
 * and Google's prebuilt "Erinome" HD voice with full barge-in support.
 */
export class GeminiLiveVoiceAgent {
  private session: Session | null = null;
  private readonly options: GeminiLiveVoiceOptions;
  private readonly callbacks: GeminiLiveCallbacks;

  constructor(
    options: GeminiLiveVoiceOptions = {},
    callbacks: GeminiLiveCallbacks = {}
  ) {
    this.options = options;
    this.callbacks = callbacks;
  }

  public isConnected(): boolean {
    return this.session !== null;
  }

  public async connect(): Promise<void> {
    if (this.session) {
      await this.close();
    }

    const apiKey = resolveGeminiApiKey(this.options.apiKey);
    const model = this.options.model?.trim() || getGeminiLiveModel();
    const config = buildGeminiLiveConfig(this.options);

    // Live API (BidiGenerateContent) requires apiVersion: 'v1beta'.
    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: { apiVersion: 'v1beta' },
    });

    this.session = await ai.live.connect({
      model,
      config,
      callbacks: {
        onopen: () => {
          this.callbacks.onOpen?.();
        },
        onmessage: (message: LiveServerMessage) => {
          this.handleServerMessage(message);
        },
        onerror: (err: unknown) => {
          this.callbacks.onError?.(err);
        },
        onclose: (event: CloseEvent) => {
          this.session = null;
          this.callbacks.onClose?.({
            code: event?.code,
            reason: event?.reason,
          });
        },
      },
    });
  }

  private handleServerMessage(message: LiveServerMessage): void {
    if (message.goAway) {
      this.callbacks.onGoAway?.(message.goAway.timeLeft);
    }

    const content = message.serverContent;
    if (!content) return;

    // Process every part because a single server event can carry multiple parts.
    if (content.modelTurn?.parts) {
      for (const part of content.modelTurn.parts) {
        if (part.inlineData?.data) {
          this.callbacks.onAudioChunk?.(
            part.inlineData.data,
            part.inlineData.mimeType || 'audio/pcm;rate=24000'
          );
        }
      }
    }

    if (content.inputTranscription?.text) {
      this.callbacks.onInputTranscript?.(content.inputTranscription.text);
    }

    if (content.outputTranscription?.text) {
      this.callbacks.onOutputTranscript?.(content.outputTranscription.text);
    }

    if (content.interrupted === true) {
      this.callbacks.onInterrupted?.();
    }

    if (content.turnComplete === true) {
      this.callbacks.onTurnComplete?.();
    }
  }

  /** Streams a 16-bit little-endian mono PCM audio chunk to Gemini Live. */
  public sendAudioChunk(pcmBase64: string, sampleRate: 8000 | 16000 = 16000): void {
    if (!this.session) {
      throw new Error('Gemini Live session is not connected.');
    }
    this.session.sendRealtimeInput({
      audio: {
        data: pcmBase64,
        mimeType: `audio/pcm;rate=${sampleRate}`,
      },
    });
  }

  /** Sends a text turn over the active Live session. */
  public sendText(text: string): void {
    if (!this.session) {
      throw new Error('Gemini Live session is not connected.');
    }
    this.session.sendRealtimeInput({ text });
  }

  /** Flushes buffered user audio (Hybrid VAD / end of utterance). */
  public endAudioStream(): void {
    if (!this.session) return;
    this.session.sendRealtimeInput({ audioStreamEnd: true });
  }

  /** Closes the upstream Gemini Live session cleanly to avoid idle timeout billing. */
  public async close(): Promise<void> {
    const active = this.session;
    this.session = null;
    if (active) {
      active.close();
    }
  }
}
