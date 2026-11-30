import path from "node:path";
import { fileURLToPath } from "node:url";
import { env, AutoTokenizer, AutoModel } from "@huggingface/transformers";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// 1. Configure local model caching and execution environment
env.cacheDir = path.resolve(__dirname, ".cache");

const MODEL_ID = "Xenova/bge-small-en-v1.5";

// 2. Parse input sentence from CLI arguments or use default
const inputSentence = process.argv.slice(2).join(" ").trim() ||
  "Retrieval-Augmented Generation enhances large language models with external knowledge.";




async function runEmbeddingExperiment(text) {
  console.log("=".repeat(70));
  console.log("LOCAL EMBEDDING EXPERIMENT: BAAI/bge-small-en-v1.5");
  console.log("=".repeat(70));

  // --- STAGE 1: TOKENIZATION ---
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
  const tokenized = tokenizer(text);

  // Extract token IDs and string tokens
  const tokenIds = Array.from(tokenized.input_ids.data).map(Number);
  const tokenCount = tokenIds.length;
  const tokens = tokenizer.model.convert_ids_to_tokens(tokenIds);

  // --- STAGE 2: MODEL INFERENCE ---
  const model = await AutoModel.from_pretrained(MODEL_ID, { dtype: "fp32" });
  const modelOutputs = await model(tokenized);

  // last_hidden_state dimensions: [batch_size (1), sequence_length, hidden_dimension (384)]
  const lastHiddenState = modelOutputs.last_hidden_state;
  const [batchSize, seqLen, hiddenDim] = lastHiddenState.dims;

  // --- STAGE 3: POOLING ---
  // BGE models use [CLS] token representation (token at index 0)
  const clsEmbedding = Array.from(lastHiddenState[0][0].data);

  // Calculate unnormalized L2 norm
  const rawL2Norm = Math.sqrt(clsEmbedding.reduce((sum, val) => sum + val * val, 0));

  // --- STAGE 4: NORMALIZATION ---
  // L2 normalization: v / ||v||_2
  const normalizedEmbedding = clsEmbedding.map((val) => val / rawL2Norm);

  // Calculate normalized L2 norm to verify
  const normalizedL2Norm = Math.sqrt(
    normalizedEmbedding.reduce((sum, val) => sum + val * val, 0)
  );
  const isNormalized = Math.abs(normalizedL2Norm - 1.0) < 1e-5;

  // --- REPORTING OUTPUTS ---
  console.log("\n[1] Original Input Text:");
  console.log(`    "${text}"`);

  console.log("\n[2] Token IDs:");
  console.log(`    [ ${tokenIds.join(", ")} ]`);

  console.log("\n[3] Tokens Breakdown:");
  console.log(`    Tokens: [ ${tokens.map((t) => `'${t}'`).join(", ")} ]`);
  console.log(`    Token Count: ${tokenCount}`);

  console.log("\n[4] Embedding Vector Dimensions:");
  console.log(`    Batch Size: ${batchSize}`);
  console.log(`    Sequence Length: ${seqLen}`);
  console.log(`    Embedding Dimensions: ${hiddenDim} (Dense float32 vector)`);

  console.log("\n[5] First 10 Embedding Values:");
  const first10 = normalizedEmbedding.slice(0, 10).map((v) => Number(v.toFixed(7)));
  console.log(`    [ ${first10.join(", ")} ]`);

  console.log("\n[6] Normalization Status:");
  console.log(`    Pre-normalization L2 Norm:  ${rawL2Norm.toFixed(6)}`);
  console.log(`    Post-normalization L2 Norm: ${normalizedL2Norm.toFixed(6)}`);
  console.log(`    Is Normalized (L2 Norm ≈ 1.0): ${isNormalized}`);

  console.log("\n" + "=".repeat(70));

  return {
    text,
    tokenIds,
    tokenCount,
    dimensions: hiddenDim,
    first10,
    isNormalized,
    normalizedL2Norm,
  };
}






runEmbeddingExperiment(inputSentence).catch((err) => {
  console.error("Experiment failed:", err);
  process.exit(1);
});
