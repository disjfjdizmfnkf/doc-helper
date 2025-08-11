import { Ollama, OllamaEmbeddings } from "@langchain/ollama";
import { Document } from "langchain/document";
import { TextLoader } from "langchain/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { fileURLToPath } from "node:url";
import {
  RunnableSequence,
  RunnablePassthrough,
  RunnableBranch,
  RunnableWithMessageHistory,
} from "@langchain/core/runnables";
import { MultiQueryRetriever } from "langchain/retrievers/multi_query";
import path from "node:path";
import process from "node:process";
import { BaseMessage } from "@langchain/core/messages";
import { ChatMessageHistory } from "langchain/stores/message/in_memory";

// --- 1. 配置中心 (Centralized Configuration) ---
// 将所有配置项集中管理，便于维护和调整。这是工程化的第一步。
const config = {
  llm: {
    baseUrl: "http://localhost:11435",
    model: "llama3.2:3b",
    temperature: 0.5,
    numCtx: 4096,
  },
  embeddings: {
    model: "nomic-embed-text", // 推荐使用专门为嵌入优化的模型
  },
  vectorStore: {
    path: "./db/qiu_faiss",
  },
  retriever: {
    k: 5, // 检索时返回的文档数量
  },
  document: {
    path: "data/qiu.txt",
    chunkSize: 500,
    chunkOverlap: 100,
  },
};

const baseDir = path.dirname(fileURLToPath(import.meta.url));

// --- 2. 模型和嵌入初始化 (Model and Embeddings Initialization) ---
const model = new Ollama(config.llm);
const embeddings = new OllamaEmbeddings(config.embeddings);

// --- 3. 辅助函数 (Helper Functions) ---

/**
 * 格式化对话历史，以便在提示模板中使用。
 * @param {BaseMessage[]} chatHistory - LangChain的对话历史消息数组
 * @returns {string} 格式化后的字符串
 */
const formatChatHistory = (chatHistory: BaseMessage[]): string => {
  if (!chatHistory || chatHistory.length === 0) {
    return "无";
  }
  return chatHistory
    .map((message) => {
      if (message._getType() === "human") {
        return `用户: ${message.content}`;
      }
      if (message._getType() === "ai") {
        return `助手: ${message.content}`;
      }
      // 对于其他类型的消息，可以根据需要进行处理
      return `${message._getType()}: ${message.content}`;
    })
    .join("\n");
};

/**
 * 将检索到的文档对象数组转换为单个字符串。
 * @param {Document[]} documents - 文档数组
 * @returns {string} 拼接后的页面内容
 */
const convertDocsToString = (documents: Document[]): string => {
  return documents.map((doc) => doc.pageContent).join("\n\n---\n\n");
};

// --- 4. 向量存储初始化 (Vector Store Initialization) ---

/**
 * 初始化向量存储。如果数据库已存在，则加载；否则，创建并保存。
 * @returns {Promise<FaissStore>}
 */
async function initializeVectorStore(): Promise<FaissStore> {
  const dbPath = path.join(baseDir, config.vectorStore.path);
  try {
    // 尝试加载已存在的向量存储
    console.log("正在加载已存在的向量数据库...");
    const vectorStore = await FaissStore.load(dbPath, embeddings);
    console.log("向量数据库加载成功。");
    return vectorStore;
  } catch (_error) {
    // 如果加载失败，则创建新的数据库
    console.log("未找到现有向量数据库，正在创建新的数据库...");
    const loader = new TextLoader(path.join(baseDir, config.document.path));
    const docs = await loader.load();

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: config.document.chunkSize,
      chunkOverlap: config.document.chunkOverlap,
    });
    const splitDocs = await splitter.splitDocuments(docs);

    console.log(`正在将 ${splitDocs.length} 个文档片段嵌入并存入向量数据库...`);
    const vectorStore = await FaissStore.fromDocuments(splitDocs, embeddings);
    await vectorStore.save(dbPath);
    console.log("新的向量数据库创建并保存成功。");
    return vectorStore;
  }
}

// --- 5. 核心RAG链的构建 (Building the Core RAG Chains) ---

// ## 5.1 查询重写链 (Condense Question Chain) ##
const CONDENSE_QUESTION_TEMPLATE = `
基于以下对话历史和最新的用户问题，将用户问题重写为一个独立的问题，该问题可以在没有对话历史的情况下被理解。

对话历史:
{chat_history}

最新问题: {question}

请将上述问题重写为一个独立、明确的问题。仅返回重写后的问题。
重写后的独立问题:`;
const condenseQuestionPrompt = ChatPromptTemplate.fromTemplate(
  CONDENSE_QUESTION_TEMPLATE
);

const standaloneQuestionChain = RunnableSequence.from([
  {
    question: (input: { question: string; chat_history: BaseMessage[] }) =>
      input.question,
    chat_history: (input: { question: string; chat_history: BaseMessage[] }) =>
      formatChatHistory(input.chat_history),
  },
  condenseQuestionPrompt,
  model,
  new StringOutputParser(),
]);

// ## 5.2 最终问答链 (Final Answering Chain) ##
const SYSTEM_TEMPLATE = `
你是一个熟读刘慈欣的《球状闪电》的终极原著党，精通根据作品原文详细解释和回答问题。
回答必须完全基于下面提供的“原文相关内容”。
如果“原文相关内容”中没有足够信息，必须明确回答“根据提供的原文，我无法回答这个问题”。

--- 原文相关内容 ---
{context}
--------------------

问题: {question}

请给出你的回答:`;
const answerPrompt = ChatPromptTemplate.fromMessages([
  ["system", SYSTEM_TEMPLATE],
  ["human", "{question}"],
]);

const answerChain = RunnableSequence.from([
  answerPrompt,
  model,
  new StringOutputParser(),
]);

// --- 6. 完整的、具备逻辑路由和记忆的对话式RAG链 ---

// 用于存储不同会话的内存实例
const messageHistories: Record<string, ChatMessageHistory> = {};

interface ConversationalChainInput {
  question: string;
  chat_history: BaseMessage[];
}

/**
 * 创建完整的、带记忆的RAG链。
 */
async function createFullRagChain() {
  const vectorStore = await initializeVectorStore();
  const retriever = MultiQueryRetriever.fromLLM({
    llm: model,
    retriever: vectorStore.asRetriever(config.retriever.k),
  });

  // 核心对话逻辑
  const conversationalChain = RunnableSequence.from([
    RunnablePassthrough.assign({
      standalone_question: RunnableBranch.from([
        [
          (input: ConversationalChainInput) =>
            input.chat_history && input.chat_history.length > 0,
          standaloneQuestionChain,
        ],
        (input: ConversationalChainInput) => input.question,
      ]),
    }),
    RunnablePassthrough.assign({
      context: (input: { standalone_question: string }) =>
        retriever.invoke(input.standalone_question).then(convertDocsToString),
    }),
    (input: { context: string; standalone_question: string }) =>
      answerChain.invoke({
        context: input.context,
        question: input.standalone_question,
      }),
  ]);

  // 使用 RunnableWithMessageHistory 包装
  const chainWithMemory = new RunnableWithMessageHistory({
    runnable: conversationalChain,
    getMessageHistory: (sessionId: string) => {
      if (messageHistories[sessionId] === undefined) {
        console.log(`为 session ID: ${sessionId} 创建新的对话历史`);
        messageHistories[sessionId] = new ChatMessageHistory();
      }
      return messageHistories[sessionId];
    },
    inputMessagesKey: "question",
    historyMessagesKey: "chat_history",
  });

  return chainWithMemory;
}

// --- 7. 执行与测试 (Execution and Testing) ---
async function main() {
  console.log("正在创建带记忆功能的RAG链...");
  const fullChain = await createFullRagChain();
  console.log("RAG链创建完成，准备接收问题。\n");

  const sessionId = `test-session-${Math.random().toString(36).substring(7)}`;

  // ## 测试1: 第一个问题
  console.log("--- 测试 1: 独立问题 ---");
  const question1 = "《球状闪电》这本书中有哪些主要人物？";
  console.log(`用户问题: ${question1}`);
  console.log("助手回答 (流式输出):");

  const stream1 = await fullChain.stream(
    { question: question1 },
    { configurable: { sessionId } }
  );
  for await (const chunk of stream1) {
    process.stdout.write(chunk);
  }
  console.log("\n--------------------------\n");

  // ## 测试2: 后续问题 (自动使用历史)
  console.log("--- 测试 2: 带历史记录的后续问题 ---");
  const question2 = "他们最后怎么样了？";
  console.log(`用户问题: ${question2}`);
  console.log("助手回答 (流式输出):");

  const stream2 = await fullChain.stream(
    { question: question2 },
    { configurable: { sessionId } }
  );
  for await (const chunk of stream2) {
    process.stdout.write(chunk);
  }
  console.log("\n--------------------------\n");
}

main().catch(console.error);
