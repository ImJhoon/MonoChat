// 환경변수
const dotenv = require("dotenv");
dotenv.config();

// 의존성
const express = require("express");
const cors = require("cors");
const path = require("path");

// Provider
const { ChatGoogleGenerativeAI } = require("@langchain/google-genai");
const { ChatGroq } = require("@langchain/groq");
const { ChatOpenAI } = require("@langchain/openai");
// Core
const { PromptTemplate } = require("@langchain/core/prompts");
const { HumanMessage, SystemMessage, AIMessage } = require("@langchain/core/messages");

// 서버 구동
const PORT = process.env.PORT_04 ?? process.env.PORT ?? 3000;
const app = express();

// 미들웨어
app.use(express.json());
app.use(cors());
app.use(express.static(path.join(__dirname, "docs")));

// 엔드포인트
app.post("/chat", async (req, res) => {
  console.log("[요청 해석]");
  const { provider, modelName, ask, history } = req.body;
  let model;
  switch (provider) {
    case "google-genai":
      model = await useGoogleGenAI(modelName);
      break;
    case "groq":
      model = await useGroq(modelName);
      break;
    case "nim":
      model = await useNim(modelName);
      break;
    default:
      throw new Error("지원하지 않는 Provider");
  }

  console.log("[프롬프트 포맷팅]");

  const promptTemplate = PromptTemplate.fromTemplate(
    "다음의 요청에 대해 친절하고 간결하게 응답 : {ask}",
  );
  const formattedPrompt = await promptTemplate.format({
    ask,
  });

  console.log("[모델 호출]");

  // System Instruction — 기본 미니멀 어시스턴트 역할만 유지
  const systemMessage = new SystemMessage("당신은 친절하고 간결하게 답변하는 AI 어시스턴트입니다.");
  const messages = [systemMessage];

  if (history && Array.isArray(history)) {
    for (const h of history) {
      if (h.type === "ask") {
        messages.push(new HumanMessage(h.content));
      } else if (h.type === "answer") {
        messages.push(new AIMessage(h.content));
      }
    }
  }

  messages.push(new HumanMessage(formattedPrompt));

  console.log("[스트리밍 시작]");
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  
  // Nginx 등 프록시 환경 대비 flush
  res.flushHeaders();

  try {
    const stream = await model.stream(messages);
    for await (const chunk of stream) {
      const text = chunk.content || "";
      if (text) {
        res.write(`data: ${JSON.stringify({ text })}\n\n`);
      }
    }
    res.write("event: done\ndata: {}\n\n");
  } catch (error) {
    console.error("스트리밍 에러:", error);
    res.write(`data: ${JSON.stringify({ error: "서버 오류가 발생했습니다." })}\n\n`);
    res.write("event: done\ndata: {}\n\n");
  } finally {
    res.end();
  }
});

// 커스텀 함수
async function useGoogleGenAI(model) {
  // [Model]
  // gemini-3.1-flash-lite
  // gemma-4-26b-a4b-it // moe
  // gemma-4-31b-it // dense
  return new ChatGoogleGenerativeAI({
    apiKey: process.env.GEMINI_API_KEY,
    model,
    temperature: 0.7,
    // temperature: 0, // 고정된 응답의 형식을 바란다면 창의성/임의성을 의미하는 temperature는 최소로 (0)
    maxOutputTokens: 512,
    // json: true,
  });
}

async function useGroq(model) {
  // [Model]
  // openai/gpt-oss-20b // 빠름
  // openai/gpt-oss-120b // 생각 깊음 <- JSON Output을 목표로 하면 좀 생각이 깊은 모델 (패러미터가 높은...)
  // qwen/qwen3-32b // 추론형 모델 (thinking)
  // meta-llama/llama-4-scout-17b-16e-instruct
  return new ChatGroq({
    apiKey: process.env.GROQ_API_KEY,
    model,
    // temperature: 0,
    temperature: 0.7,
    maxOutputTokens: 512,
  });
}

async function useNim(model) {
  // [Model]
  // deepseek-ai/deepseek-v4-flash
  // deepseek-ai/deepseek-v4-pro
  // google/gemma-4-31b-it
  return new ChatOpenAI({
    apiKey: process.env.NIM_API_KEY,
    configuration: {
      baseURL: "https://integrate.api.nvidia.com/v1",
    },
    model,
    // temperature: 0,
    temperature: 0.7,
    maxOutputTokens: 512,
  });
}

// 리스너
app.listen(PORT, () => {
  console.log(`${PORT}에서 Listen 중`);
});
