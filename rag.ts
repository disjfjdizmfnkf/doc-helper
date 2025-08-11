import { Ollama, OllamaEmbeddings } from "@langchain/ollama";
import { Document } from "langchain/document";
import { TextLoader } from "langchain/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { fileURLToPath } from "node:url";
import { RunnableSequence, RunnablePassthrough, RunnableBranch } from "@langchain/core/runnables";
import { MultiQueryRetriever } from "langchain/retrievers/multi_query";
import path from "node:path";

console.log("running...");

const baseDir = path.dirname(fileURLToPath(import.meta.url));
const model = new Ollama({
  baseUrl: "http://localhost:11435",
  model: "llama3.2:3b",
  // model: "gpt-oss:20b",
  temperature: 0.7,
  numCtx: 4096, // 添加上下文长度限制
});

// 添加对话历史接口
interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

interface RAGInput {
  question: string;
  chat_history: ChatMessage[];
}

// 查询重写模板 - 将模糊查询和代词指代转换为明确的独立问题
const CONDENSE_QUESTION_TEMPLATE = `
基于以下对话历史和最新的用户问题，将用户问题重写为一个独立的问题，该问题可以在没有对话历史的情况下被理解。

对话历史:
{chat_history}

最新问题: {question}

请将上述问题重写为一个独立、明确的问题，解决任何代词指代和模糊表达：
`;

const condenseQuestionPrompt = ChatPromptTemplate.fromTemplate(CONDENSE_QUESTION_TEMPLATE);


// 创建查询重写链
const standaloneQuestionChain = RunnableSequence.from([
  {
    question: (input: RAGInput) => input.question,
    chat_history: (input: RAGInput) => formatChatHistory(input.chat_history),
  },
  condenseQuestionPrompt,
  model,
  new StringOutputParser(),
  // 清理输出，移除可能的额外文本
  (output: string) => output.trim().replace(/^独立问题[：:]\s*/, ''),
]);

const loader = new TextLoader("data/qiu.txt");
const docs = await loader.load();
const spliter = new RecursiveCharacterTextSplitter({
  chunkSize: 300,
  chunkOverlap: 50,
});

const splitDocs = await spliter.splitDocuments(docs);
const embeddings = new OllamaEmbeddings(); // 返回提供embedding能力的对象
const vectorsStore = await FaissStore.fromDocuments(splitDocs, embeddings); // 传入文本数据和提供embedding能力的对象,创建faiss持久化VS
await vectorsStore.save(path.join(baseDir, "./db/qiu"));

async function loadVectorStore() {
  const directory = path.join(baseDir, "./db/qiu");
  const embeddings = new OllamaEmbeddings();
  const vectorStore = await FaissStore.load(directory, embeddings); // 加载传入embedding因为要使用相同模型的能力

  return vectorStore;
}
const vectorStore = await loadVectorStore();
const retriever = vectorStore.asRetriever(2);

const convertDocsToString = (documents: Document[]): string => {
  return documents.map((docEl) => docEl.pageContent).join("\n");
};

// 解析用户输入返回输出匹配内容的chain
// input querry -> retrieve (doc split -> embedding -> setup vectorStore) -> formatRetrieveOutput
const contextRetriverChain = RunnableSequence.from([
  (input) => input.standalone_question, // 用户query
  retriever, // 通过retriever匹配query
  convertDocsToString,
]);

// 更新系统模板，添加对不明确问题的处理指导
const SYSTEM_TEMPLATE = `
你是一个熟读刘慈欣的《球状闪电》的终极原著党，精通根据作品原文详细解释和回答问题，你在回答时会引用作品原文。

回答指导原则：
1. 仅根据提供的原文内容回答问题
2. 如果问题模糊不清，请要求用户澄清具体想了解什么
3. 如果原文中没有相关内容，明确回答"原文中没有相关内容"
4. 引用原文时请尽量准确

以下是原文中跟用户问题相关的内容：
{context}

现在，请基于原文回答以下问题：
{question}

如果问题不够明确，请礼貌地要求用户提供更多细节。
`;


const prompt = ChatPromptTemplate.fromMessages([
  ["system", SYSTEM_TEMPLATE],
  ["human", "{question}"],
]);


const ragChain = RunnableSequence.from([
  RunnablePassthrough.assign({
    context: contextRetriverChain,
  }),
  RunnablePassthrough.assign({
    question: (input) => input.standalone_question, // 这里将 standalone_question 映射到 question
  }),
  prompt,
  model,
  new StringOutputParser(),
]);

const reply = await ragChain.invoke({
  standalone_question: "主要人物有哪些?",
});

console.log(reply);
