namespace Llm.Core.Model;

/// <summary>Stable names of the model tensors.
/// The parameter map and the pipeline view highlight by these names.</summary>
public static class ParamNames
{
   public const string TokEmb = "tok_emb";
   public const string PosEmb = "pos_emb";
   public const string Ln1Gain = "block0.ln1.gain";
   public const string Ln1Bias = "block0.ln1.bias";
   public const string Wq = "block0.attn.wq";
   public const string Wk = "block0.attn.wk";
   public const string Wv = "block0.attn.wv";
   public const string Wo = "block0.attn.wo";
   public const string Ln2Gain = "block0.ln2.gain";
   public const string Ln2Bias = "block0.ln2.bias";
   public const string W1 = "block0.ffn.w1";
   public const string B1 = "block0.ffn.b1";
   public const string W2 = "block0.ffn.w2";
   public const string B2 = "block0.ffn.b2";
   public const string LnFGain = "ln_f.gain";
   public const string LnFBias = "ln_f.bias";
}
