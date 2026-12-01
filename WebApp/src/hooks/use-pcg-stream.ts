"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  PcgConnection,
  resolveDeviceUrl,
  type PcgConnectionState,
} from "@/lib/auriscore/pcg-connection";
import { DeviceConnection } from "@/lib/auriscore/device-connection";
import { RingBuffer } from "@/lib/auriscore/ring-buffer";
import { AppAudioPreprocessor, appAudioFilterVersion } from "@/lib/auriscore/app-audio-preprocessing";
import type { AnalysisMode } from "@/lib/auriscore/analysis-result";
import {
  EXPECTED_SAMPLING_RATE,
  PROTOCOL_VERSION,
  type DeviceStatusMsg,
  type HelloMsg,
  type OrganMode,
  type PcgPacketMsg,
} from "@/lib/auriscore/protocol";

export interface PcgStream {
  /** Buffer gelombang (kapasitas 10 dtk; canvas membaca jendela 5 dtk terakhir). */
  ring: RingBuffer;
  /** Versi data — bertambah tiap paket masuk; dipakai canvas untuk tahu kapan redraw. */
  versionRef: { current: number };
  state: PcgConnectionState;
  hello: HelloMsg | null;
  status: DeviceStatusMsg | null;
  organMode: OrganMode;
  bpm: number | null;
  isMock: boolean;
  isConnected: boolean;
  isHardware: boolean;
  error: string | null;
  gatewayRttMs: number | null;
  setOrganMode: (mode: OrganMode) => void;
  setIndicator?: (mode: "heart" | "lung" | "abdomen", phase: "idle" | "recording" | "processing" | "done" | "error") => void;
  commitBpm: (bpm: number) => void;
  subscribePacket: (listener: (packet: PcgPacketMsg) => void) => () => void;
  subscribeMonitoring: (listener: (samples: ArrayLike<number> | null) => void) => () => void;
  subscribeConnection: (listener: (state: PcgConnectionState) => void) => () => void;
}

/**
 * Hook utama stream PCG: memiliki PcgConnection dan RingBuffer.
 *
 * Paket PCG TIDAK memicu render React (hanya menaikkan versionRef yang dibaca
 * loop requestAnimationFrame) supaya 20 paket/detik tidak menimbulkan re-render
 * seluruh pohon UI. Render React hanya terjadi saat status (1 dtk), mode,
 * atau state koneksi berubah.
 */
export function usePcgStream(settings: { source: "mock" | "hardware"; url: string; token: string; getToken?: () => Promise<string> } = { source: "mock", url: "", token: "" }, connectionAttempt = 0, monitorMode: AnalysisMode = "heart"): PcgStream {
  const { source, url, token, getToken } = settings;
  const [error, setError] = useState<string | null>(null);
  const [gatewayRttMs, setGatewayRttMs] = useState<number | null>(null);
  // Buffer gelombang dibuat sekali per komponen lewat lazy state initializer
  // (bukan ref) agar tidak ada akses ref saat render.
  const [ring] = useState(
    () => new RingBuffer(EXPECTED_SAMPLING_RATE, EXPECTED_SAMPLING_RATE * 10)
  );

  const versionRef = useRef(0);
  const connRef = useRef<PcgConnection | DeviceConnection | null>(null);
  const modeRef = useRef<OrganMode>("mitral");
  const packetListeners = useRef(new Set<(packet: PcgPacketMsg) => void>());
  const monitorListeners = useRef(new Set<(samples: ArrayLike<number> | null) => void>());
  const presentation = useRef<{ mode: AnalysisMode; rate?: number; seq?: number; filter?: AppAudioPreprocessor }>({ mode: monitorMode });
  const connectionListeners = useRef(new Set<(state: PcgConnectionState) => void>());

  const [state, setState] = useState<PcgConnectionState>("disconnected");
  const [hello, setHello] = useState<HelloMsg | null>(null);
  const [status, setStatus] = useState<DeviceStatusMsg | null>(null);
  const [organMode, setOrganModeState] = useState<OrganMode>("mitral");
  const [bpmDraft, setBpmDraft] = useState<number | null>(null);

  const resetMonitoring = useCallback(() => {
    presentation.current = { mode: presentation.current.mode };
    ring.clear();
    ring.resetSequence();
    versionRef.current++;
    for (const listener of monitorListeners.current) listener(null);
  }, [ring]);

  useEffect(() => {
    presentation.current.mode = monitorMode;
    resetMonitoring();
  }, [monitorMode, resetMonitoring]);

  useEffect(() => {
    if (source === "hardware" && (!url || (!getToken && token.length < 16))) {
      resetMonitoring();
      const clear = setTimeout(() => {
        setState("disconnected"); setHello(null); setStatus(null); setError(null); setGatewayRttMs(null);
      }, 0);
      for (const listener of connectionListeners.current) listener("disconnected");
      return () => clearTimeout(clear);
    }
    const handlers = {
      onHello: (msg: HelloMsg) => {
        setError(null);
        setHello(msg);
        if (source === "mock" && msg.protocol !== PROTOCOL_VERSION) {
          console.warn(
            `[pcg] versi protokol perangkat ${msg.protocol} tidak sama dengan aplikasi ${PROTOCOL_VERSION}`
          );
        }
      },
      onPacket: (msg: PcgPacketMsg) => {
        // The raw subscription is the sole input to recording, quality and inference.
        for (const listener of packetListeners.current) listener(msg);
        const previous = presentation.current;
        if (previous.seq === undefined || msg.seq > previous.seq) {
          if (previous.rate !== msg.samplingRate || (previous.seq !== undefined && msg.seq !== previous.seq + 1)) {
            resetMonitoring();
            const current = presentation.current;
            current.rate = msg.samplingRate;
            if (appAudioFilterVersion(current.mode, msg.samplingRate))
              current.filter = new AppAudioPreprocessor(current.mode, msg.samplingRate);
          }
          const current = presentation.current;
          current.seq = msg.seq;
          const samples = current.filter?.process(msg.samples) ?? msg.samples;
          ring.pushPacket(msg.seq, samples, msg.samplingRate);
          versionRef.current++;
          for (const listener of monitorListeners.current) listener(samples);
        }
        // Sinkronkan label mode dari paket (menutupi reconnect dan perubahan
        // mode yang terjadi di sisi perangkat).
        if (msg.organMode !== modeRef.current) {
          modeRef.current = msg.organMode;
          setOrganModeState(msg.organMode);
        }
      },
      onStatus: (msg: DeviceStatusMsg) => setStatus(msg),
      onModeAck: (msg: { organMode: OrganMode }) => {
        resetMonitoring();
        modeRef.current = msg.organMode;
        setOrganModeState(msg.organMode);
      },
      onStateChange: (next: PcgConnectionState) => {
        resetMonitoring();
        if (next === "connecting") { setHello(null); setStatus(null); setError(null); }
        setState(next);
        for (const listener of connectionListeners.current) listener(next);
        if (next === "connected") {
          setBpmDraft(null);
        } else if (next === "disconnected") {
          setHello(null);
        }
      },
      onError: (message: string) => setError(message),
      onLatency: (milliseconds: number | null) => setGatewayRttMs(milliseconds),
    };
    resetMonitoring();
    const connection = source === "hardware" ? new DeviceConnection({ url, token, getToken }, handlers)
      : new PcgConnection(resolveDeviceUrl(), handlers);

    connRef.current = connection;
    connection.connect();

    return () => {
      connection.close();
      connRef.current = null;
    };
  }, [ring, source, url, token, getToken, connectionAttempt, resetMonitoring]);

  const setOrganMode = useCallback((mode: OrganMode) => {
    connRef.current?.setMode(mode);
  }, []);

  const setIndicator = useCallback((mode: "heart" | "lung" | "abdomen", phase: "idle" | "recording" | "processing" | "done" | "error") => {
    if (connRef.current instanceof DeviceConnection) connRef.current.setIndicator(mode, phase);
  }, []);

  const commitBpm = useCallback((bpm: number) => {
    setBpmDraft(bpm);
    connRef.current?.setBpm(bpm);
  }, []);

  const subscribePacket = useCallback((listener: (packet: PcgPacketMsg) => void) => {
    packetListeners.current.add(listener);
    return () => { packetListeners.current.delete(listener); };
  }, []);
  const subscribeMonitoring = useCallback((listener: (samples: ArrayLike<number> | null) => void) => {
    monitorListeners.current.add(listener);
    return () => { monitorListeners.current.delete(listener); };
  }, []);
  const subscribeConnection = useCallback((listener: (state: PcgConnectionState) => void) => {
    connectionListeners.current.add(listener);
    return () => { connectionListeners.current.delete(listener); };
  }, []);

  const bpm = bpmDraft ?? status?.bpm ?? null;
  const isMock = hello !== null && hello.device.toLowerCase().includes("mock");

  return {
    ring,
    versionRef,
    state,
    hello,
    status,
    organMode,
    bpm,
    isMock,
    isConnected: state === "connected",
    isHardware: source === "hardware",
    error,
    gatewayRttMs,
    setOrganMode,
    setIndicator,
    commitBpm,
    subscribePacket,
    subscribeMonitoring,
    subscribeConnection,
  };
}
