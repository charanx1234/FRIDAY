import { describe, it, expect, afterEach } from 'vitest';
import { ActivityHandling, EndSensitivity, Modality, StartSensitivity } from '@google/genai';
import {
  DEFAULT_GEMINI_TTS_MODEL,
  DEFAULT_GEMINI_VOICE,
  buildGeminiTtsRequestBody,
  ensureWavBuffer,
  getGeminiTtsModel,
  getGeminiVoiceName,
  wrapPcmAsWav,
} from '../src/services/voice/neuralVoice';
import {
  DEFAULT_GEMINI_LIVE_LANGUAGE,
  DEFAULT_GEMINI_LIVE_MODEL,
  GeminiLiveVoiceAgent,
  buildGeminiLiveConfig,
  buildSpokenSystemInstruction,
  getGeminiLiveLanguage,
  getGeminiLiveModel,
  getGeminiLiveVoice,
  resolveGeminiApiKey,
} from '../src/services/voice/geminiLiveAgent';

describe('Gemini Erinome HD Voice (TTS & Live API)', () => {
  const savedEnv = { ...process.env };

  afterEach(() => {
    process.env = { ...savedEnv };
  });

  it('defaults Gemini TTS to gemini-3.8-flash-tts with the Erinome HD voice', () => {
    delete process.env.GEMINI_TTS_MODEL;
    delete process.env.GEMINI_VOICE_NAME;

    expect(DEFAULT_GEMINI_TTS_MODEL).toBe('gemini-3.8-flash-tts');
    expect(DEFAULT_GEMINI_VOICE).toBe('Erinome');
    expect(getGeminiTtsModel()).toBe('gemini-3.8-flash-tts');
    expect(getGeminiVoiceName()).toBe('Erinome');
  });

  it('builds a verbatim Gemini TTS request body with prebuilt Erinome voice', () => {
    const body = buildGeminiTtsRequestBody('Hello from FRIDAY.', { languageCode: 'en-US' });

    expect(body.contents).toEqual([{ parts: [{ text: 'Hello from FRIDAY.' }] }]);
    expect(body.generationConfig.responseModalities).toEqual(['AUDIO']);
    expect(body.generationConfig.speechConfig).toEqual({
      voiceConfig: {
        prebuiltVoiceConfig: { voiceName: 'Erinome' },
      },
      languageCode: 'en-US',
    });
  });

  it('does not double-wrap RIFF WAV buffers from gemini-3.8-flash-tts', () => {
    const pcm = Buffer.alloc(4800);
    const alreadyWav = wrapPcmAsWav(pcm, 24000);

    const ensuredFromWav = ensureWavBuffer(alreadyWav, 'audio/wav', 24000);
    expect(ensuredFromWav).toBe(alreadyWav);
    expect(ensuredFromWav.length).toBe(44 + pcm.length);

    const ensuredFromPcm = ensureWavBuffer(pcm, 'audio/l16;rate=24000', 24000);
    expect(ensuredFromPcm.subarray(0, 4).toString('ascii')).toBe('RIFF');
    expect(ensuredFromPcm.subarray(8, 12).toString('ascii')).toBe('WAVE');
    expect(ensuredFromPcm.length).toBe(44 + pcm.length);
  });

  it('builds a Gemini Live API config with Erinome, AUDIO modality, transcripts, and barge-in VAD', () => {
    delete process.env.GEMINI_LIVE_MODEL;
    delete process.env.GEMINI_VOICE_NAME;
    delete process.env.GEMINI_VOICE_LANGUAGE;

    expect(getGeminiLiveModel()).toBe(DEFAULT_GEMINI_LIVE_MODEL);
    expect(getGeminiLiveVoice()).toBe('Erinome');
    expect(getGeminiLiveLanguage()).toBe(DEFAULT_GEMINI_LIVE_LANGUAGE);

    const config = buildGeminiLiveConfig({ languageCode: 'en-US' });
    expect(config.responseModalities).toEqual([Modality.AUDIO]);
    expect(config.speechConfig).toEqual({
      voiceConfig: {
        prebuiltVoiceConfig: {
          voiceName: 'Erinome',
        },
      },
      languageCode: 'en-US',
    });
    expect(config.inputAudioTranscription).toEqual({});
    expect(config.outputAudioTranscription).toEqual({});
    expect(config.realtimeInputConfig?.activityHandling).toBe(
      ActivityHandling.START_OF_ACTIVITY_INTERRUPTS
    );
    expect(config.realtimeInputConfig?.automaticActivityDetection?.disabled).toBe(false);
    expect(config.realtimeInputConfig?.automaticActivityDetection?.startOfSpeechSensitivity).toBe(
      StartSensitivity.START_SENSITIVITY_HIGH
    );
    expect(config.realtimeInputConfig?.automaticActivityDetection?.endOfSpeechSensitivity).toBe(
      EndSensitivity.END_SENSITIVITY_HIGH
    );
  });

  it('supports disabling barge-in interruptions when explicitly requested', () => {
    const config = buildGeminiLiveConfig({ enableBargeIn: false });
    expect(config.realtimeInputConfig?.activityHandling).toBe(ActivityHandling.NO_INTERRUPTION);
  });

  it('generates spoken-only system instructions tailored for Erinome', () => {
    const instruction = buildSpokenSystemInstruction({
      agentPurpose: 'a helpful customer support voice agent',
      languageCode: 'en-GB',
    });

    expect(instruction).toContain('helpful customer support voice agent');
    expect(instruction).toContain('en-GB');
    expect(instruction).toContain('Never read markdown symbols');
    expect(instruction).toContain('interrupt');
  });

  it('honors GEMINI_API_KEY env var override and initializes disconnected Live agent', () => {
    process.env.GEMINI_API_KEY = 'test-env-key';
    expect(resolveGeminiApiKey()).toBe('test-env-key');

    const agent = new GeminiLiveVoiceAgent({ languageCode: 'en-US' });
    expect(agent.isConnected()).toBe(false);
  });

  it('respects environment variable overrides for model, voice, and locale', () => {
    process.env.GEMINI_TTS_MODEL = 'gemini-3.8-flash-lite-tts';
    process.env.GEMINI_LIVE_MODEL = 'gemini-live-1';
    process.env.GEMINI_VOICE_NAME = 'Erinome';
    process.env.GEMINI_VOICE_LANGUAGE = 'hi-IN';

    expect(getGeminiTtsModel()).toBe('gemini-3.8-flash-lite-tts');
    expect(getGeminiLiveModel()).toBe('gemini-live-1');
    expect(getGeminiVoiceName()).toBe('Erinome');
    expect(getGeminiLiveLanguage()).toBe('hi-IN');
  });
});
