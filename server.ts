import dns from "node:dns/promises";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express, { type Request, type Response } from "express";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === "production";

type LocalRuntimeKind = "ollama" | "lmstudio" | "llamacpp" | "openai-compatible";

interface ChatMessageInput {
  role: "system" | "user" | "assistant";
  content: string;
}

function isPrivateOrBlockedIp(ip: string): boolean {
  const normalized = ip.toLowerCase().replace(/^::ffff:/, "");

  if (net.isIPv4(normalized)) {
    const parts = normalized.split(".").map(Number);
    if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) return true;
    const [a, b] = parts;
    if (a === 0) return true;
    if (a === 10) return true;
    if (a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
    if (a >= 224) return true;
    return false;
  }

  if (net.isIPv6(normalized)) {
    if (normalized === "::1" || normalized === "::") return true;
    if (normalized.startsWith("fc") || normalized.startsWith("fd")) return true;
    if (normalized.startsWith("fe8") || normalized.startsWith("fe9") || normalized.startsWith("fea") || normalized.startsWith("feb")) {
      return true;
    }
    return false;
  }

  return true;
}

async function validateProxyTargetUrl(rawUrl: string): Promise<{ ok: true; url: URL } | { ok: false; error: string }> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    return { ok: false, error: "Invalid endpoint URL. Expected a valid http:// or https:// URL." };
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { ok: false, error: "Only http:// and https:// endpoints are supported." };
  }

  if (parsed.username || parsed.password) {
    return { ok: false, error: "Credentials embedded in the URL are not allowed." };
  }

  const host = parsed.hostname.toLowerCase();
  if (
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host === "metadata.google.internal" ||
    host === "metadata" ||
    host === "host.docker.internal"
  ) {
    return {
      ok: false,
      error:
        "Localhost endpoints run on your machine rather than the cloud preview server. Switch Connection Mode to 'Direct from browser' for localhost URLs.",
    };
  }

  if (net.isIP(host)) {
    if (isPrivateOrBlockedIp(host)) {
      return {
        ok: false,
        error:
          "Private and loopback IP addresses cannot be reached from the cloud proxy. Switch Connection Mode to 'Direct from browser' for local network endpoints.",
      };
    }
    return { ok: true, url: parsed };
  }

  try {
    const records = await dns.lookup(host, { all: true });
    if (records.length === 0) {
      return { ok: false, error: "Could not resolve the target host." };
    }
    for (const record of records) {
      if (isPrivateOrBlockedIp(record.address)) {
        return {
          ok: false,
          error:
            "Target host resolves to a private or loopback IP address. Use 'Direct from browser' mode for local network endpoints.",
        };
      }
    }
  } catch {
    return { ok: false, error: "Unable to resolve target host DNS." };
  }

  return { ok: true, url: parsed };
}

function resolveUpstreamEndpoint(
  baseUrl: string,
  runtime: LocalRuntimeKind,
  endpointType: "models" | "chat",
): string {
  const clean = baseUrl.replace(/\/+$/, "");
  if (runtime === "ollama") {
    const root = clean.replace(/\/v1$/, "");
    return endpointType === "models" ? `${root}/api/tags` : `${root}/api/chat`;
  }
  const hasV1 = clean.endsWith("/v1");
  const prefix = hasV1 ? clean : `${clean}/v1`;
  return endpointType === "models" ? `${prefix}/models` : `${prefix}/chat/completions`;
}

function validateMessages(raw: unknown): ChatMessageInput[] | null {
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > 100) return null;
  const result: ChatMessageInput[] = [];
  for (const item of raw) {
    if (typeof item !== "object" || item === null) return null;
    const role = (item as Record<string, unknown>).role;
    const content = (item as Record<string, unknown>).content;
    if (role !== "system" && role !== "user" && role !== "assistant") return null;
    if (typeof content !== "string" || content.length > 100_000) return null;
    result.push({ role, content });
  }
  return result;
}

function isValidRuntime(value: unknown): value is LocalRuntimeKind {
  return value === "ollama" || value === "lmstudio" || value === "llamacpp" || value === "openai-compatible";
}

function createApp() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({
      ok: true,
      serverLocalLlmConfigured: Boolean(process.env.LOCAL_LLM_BASE_URL?.trim()),
    });
  });

  app.post("/api/local-models/discover", async (req: Request, res: Response) => {
    const body = req.body as Record<string, unknown>;
    const runtime: LocalRuntimeKind = isValidRuntime(body?.runtime) ? body.runtime : "openai-compatible";
    const useServerDefault = body?.useServerDefault === true;
    const rawBaseUrl = useServerDefault
      ? (process.env.LOCAL_LLM_BASE_URL ?? "").trim()
      : typeof body?.baseUrl === "string"
        ? body.baseUrl.trim()
        : "";

    if (!rawBaseUrl) {
      res.status(400).json({ error: "Missing baseUrl for model discovery." });
      return;
    }

    if (!useServerDefault) {
      const check = await validateProxyTargetUrl(rawBaseUrl);
      if (!check.ok) {
        res.status(400).json({ error: check.error });
        return;
      }
    }

    const upstreamUrl = resolveUpstreamEndpoint(rawBaseUrl, runtime, "models");
    const apiKey = useServerDefault
      ? (process.env.LOCAL_LLM_API_KEY ?? "").trim()
      : typeof body?.apiKey === "string"
        ? body.apiKey.trim()
        : "";

    const headers: Record<string, string> = { Accept: "application/json" };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    try {
      const upstream = await fetch(upstreamUrl, {
        method: "GET",
        headers,
        signal: AbortSignal.timeout(12_000),
      });

      if (!upstream.ok) {
        const text = await upstream.text().catch(() => "");
        res.status(502).json({
          error: `Upstream endpoint returned HTTP ${upstream.status}${text ? `: ${text.slice(0, 200)}` : ""}`,
        });
        return;
      }

      const data = (await upstream.json()) as Record<string, unknown>;
      res.json({ ok: true, runtime, data });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to reach endpoint";
      res.status(502).json({ error: `Could not connect to endpoint: ${message}` });
    }
  });

  app.post("/api/local-models/chat", async (req: Request, res: Response) => {
    const body = req.body as Record<string, unknown>;
    const runtime: LocalRuntimeKind = isValidRuntime(body?.runtime) ? body.runtime : "openai-compatible";
    const useServerDefault = body?.useServerDefault === true;
    const rawBaseUrl = useServerDefault
      ? (process.env.LOCAL_LLM_BASE_URL ?? "").trim()
      : typeof body?.baseUrl === "string"
        ? body.baseUrl.trim()
        : "";
    const model = typeof body?.model === "string" ? body.model.trim() : "";
    const messages = validateMessages(body?.messages);
    const temperature =
      typeof body?.temperature === "number" && body.temperature >= 0 && body.temperature <= 2
        ? body.temperature
        : 0.3;
    const maxTokens =
      typeof body?.maxTokens === "number" && body.maxTokens >= 16 && body.maxTokens <= 32768
        ? Math.floor(body.maxTokens)
        : 2048;
    const contextWindow =
      typeof body?.contextWindow === "number" && body.contextWindow >= 1024 && body.contextWindow <= 262144
        ? Math.floor(body.contextWindow)
        : undefined;
    const gpuLayers =
      typeof body?.gpuLayers === "number" && body.gpuLayers >= 0 && body.gpuLayers <= 512
        ? Math.floor(body.gpuLayers)
        : undefined;
    const cpuThreads =
      typeof body?.cpuThreads === "number" && body.cpuThreads >= 1 && body.cpuThreads <= 256
        ? Math.floor(body.cpuThreads)
        : undefined;

    if (!rawBaseUrl) {
      res.status(400).json({ error: "Missing endpoint URL." });
      return;
    }
    if (!model || model.length > 200) {
      res.status(400).json({ error: "Invalid or missing model ID." });
      return;
    }
    if (!messages) {
      res.status(400).json({ error: "Invalid messages payload." });
      return;
    }

    if (!useServerDefault) {
      const check = await validateProxyTargetUrl(rawBaseUrl);
      if (!check.ok) {
        res.status(400).json({ error: check.error });
        return;
      }
    }

    const upstreamUrl = resolveUpstreamEndpoint(rawBaseUrl, runtime, "chat");
    const apiKey = useServerDefault
      ? (process.env.LOCAL_LLM_API_KEY ?? "").trim()
      : typeof body?.apiKey === "string"
        ? body.apiKey.trim()
        : "";

    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    const ollamaOptions: Record<string, number> = {
      temperature,
      num_predict: maxTokens,
    };
    if (contextWindow !== undefined) ollamaOptions.num_ctx = contextWindow;
    if (gpuLayers !== undefined) ollamaOptions.num_gpu = gpuLayers;
    if (cpuThreads !== undefined) ollamaOptions.num_thread = cpuThreads;

    const payload =
      runtime === "ollama"
        ? {
            model,
            messages,
            stream: true,
            options: ollamaOptions,
          }
        : {
            model,
            messages,
            temperature,
            max_tokens: maxTokens,
            stream: true,
          };

    const controller = new AbortController();
    req.on("close", () => controller.abort());

    try {
      const upstream = await fetch(upstreamUrl, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!upstream.ok || !upstream.body) {
        const text = await upstream.text().catch(() => "");
        res.status(502).json({
          error: `Model endpoint returned HTTP ${upstream.status}${text ? `: ${text.slice(0, 240)}` : ""}`,
        });
        return;
      }

      res.setHeader("Content-Type", upstream.headers.get("content-type") || "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");

      const reader = upstream.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            res.write(Buffer.from(value));
          }
        }
      } finally {
        reader.releaseLock();
        res.end();
      }
    } catch (err) {
      if (controller.signal.aborted) {
        res.end();
        return;
      }
      const message = err instanceof Error ? err.message : "Stream failed";
      if (!res.headersSent) {
        res.status(502).json({ error: `Model request failed: ${message}` });
      } else {
        res.end();
      }
    }
  });

  return app;
}

export interface StartServerOptions {
  port?: number;
  host?: string;
  distDir?: string;
  production?: boolean;
}

export async function startServer(options: StartServerOptions = {}) {
  const app = createApp();
  const useProd = options.production ?? IS_PROD;
  const listenPort = options.port ?? PORT;
  const listenHost = options.host ?? "0.0.0.0";
  const staticDistDir = options.distDir ?? path.resolve(__dirname, "dist");

  if (!useProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(staticDistDir));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(staticDistDir, "index.html"));
    });
  }

  return new Promise<{ server: import("node:http").Server; port: number; close: () => Promise<void> }>(
    (resolve, reject) => {
      const server = app.listen(listenPort, listenHost, () => {
        const addr = server.address();
        const actualPort = typeof addr === "object" && addr ? addr.port : listenPort;
        console.log(`T3 Code server listening on http://${listenHost}:${actualPort}`);
        resolve({
          server,
          port: actualPort,
          close: () =>
            new Promise<void>((resClose, rejClose) => {
              server.close((err) => (err ? rejClose(err) : resClose()));
            }),
        });
      });
      server.on("error", reject);
    },
  );
}

if (process.env.T3_ELECTRON_EMBEDDED !== "1") {
  startServer().catch((err) => {
    console.error("Failed to start T3 Code server:", err);
    process.exit(1);
  });
}
