using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;

namespace Llm.Stories.Tests;

/// <summary>Weights and a slow second implementation of the forward pass for the model tests.</summary>
internal static class StoriesTestSupport
{
   public static readonly StoriesConfig TinyConfig = new(Blocks: 2, DModel: 8, Heads: 2, FeedForward: 16, Context: 6, Vocab: 20);

   /// <summary>Random weights with a large enough scale that every path of the model matters:
   /// matrices ~ N(0, std), LayerNorm gains 1 + noise, biases noise.</summary>
   public static StoriesWeights RandomWeights(StoriesConfig config, long seed, double std = 0.4)
   {
      var weights = new StoriesWeights(config);
      var random = new DeterministicRandom(seed);
      foreach (var tensor in weights.Spec.Tensors)
      {
         var values = weights.Get(tensor);
         var isGain = tensor.Name.EndsWith(".gain", StringComparison.Ordinal);
         var isBias = tensor.Name.EndsWith(".bias", StringComparison.Ordinal) || tensor.Name.EndsWith(".b1", StringComparison.Ordinal) || tensor.Name.EndsWith(".b2", StringComparison.Ordinal);
         for (var i = 0; i < values.Length; i++)
         {
            var noise = random.NextGaussian();
            values[i] = (float)(isGain ? 1 + (0.2 * noise) : isBias ? 0.2 * noise : std * noise);
         }
      }

      return weights;
   }

   /// <summary>The documented golden formula: <c>w[i] = 0.1 * sin(0.37 * i + k)</c> with <c>k</c> the
   /// tensor's position in file order, rounded to float32; LayerNorm gains get <c>1 +</c> that value.
   /// The Python script <c>export_stories_golden.py</c> builds the same weights.</summary>
   public static StoriesWeights FormulaWeights(StoriesConfig config)
   {
      var weights = new StoriesWeights(config);
      for (var k = 0; k < weights.Spec.Tensors.Count; k++)
      {
         var tensor = weights.Spec.Tensors[k];
         var values = weights.Get(tensor);
         var gain = tensor.Name.EndsWith(".gain", StringComparison.Ordinal);
         for (var i = 0; i < values.Length; i++)
         {
            var w = 0.1 * Math.Sin((0.37 * i) + k);
            values[i] = (float)(gain ? 1 + w : w);
         }
      }

      return weights;
   }

   public static int[] RandomTokens(int count, int vocab, long seed)
   {
      var random = new DeterministicRandom(seed);
      var tokens = new int[count];
      for (var i = 0; i < count; i++)
         tokens[i] = (int)(random.NextUInt64() % (ulong)vocab);
      return tokens;
   }
}

/// <summary>Plain-loop forward pass in <see cref="double"/>, written from the architecture and not from
/// the production code: no <c>IMatMul</c>, no vectors, the causal mask applied as -1e9 before the
/// softmax. Guards against a mistake shared by the production code and the checked-in vectors.</summary>
internal static class NaiveStoriesForward
{
   private const double Epsilon = 1e-5;

   /// <summary>Logits for one window, <c>[T][vocab]</c>, from weights given as a flat double array in
   /// the spec's layout.</summary>
   public static double[][] Logits(StoriesSpec spec, double[] w, int[] tokens)
   {
      var c = spec.Config;
      var d = c.DModel;
      var hs = c.HeadSize;
      var t = tokens.Length;

      double[] Get(string name) => w.AsSpan(spec.Find(name).Offset, spec.Find(name).Count).ToArray();

      var tokEmb = Get(StoriesNames.TokEmb);
      var posEmb = Get(StoriesNames.PosEmb);

      var x = new double[t][];
      for (var i = 0; i < t; i++)
      {
         x[i] = new double[d];
         for (var j = 0; j < d; j++)
            x[i][j] = tokEmb[(tokens[i] * d) + j] + posEmb[(i * d) + j];
      }

      for (var b = 0; b < c.Blocks; b++)
      {
         var h1 = LayerNorm(x, Get(StoriesNames.Block(b, "ln1.gain")), Get(StoriesNames.Block(b, "ln1.bias")));
         var q = MatMul(h1, Get(StoriesNames.Block(b, "attn.wq")), d, d);
         var k = MatMul(h1, Get(StoriesNames.Block(b, "attn.wk")), d, d);
         var v = MatMul(h1, Get(StoriesNames.Block(b, "attn.wv")), d, d);

         var ctx = new double[t][];
         for (var i = 0; i < t; i++)
            ctx[i] = new double[d];

         for (var head = 0; head < c.Heads; head++)
         {
            for (var i = 0; i < t; i++)
            {
               var scores = new double[t];
               for (var j = 0; j < t; j++)
               {
                  var dot = 0.0;
                  for (var e = 0; e < hs; e++)
                     dot += q[i][(head * hs) + e] * k[j][(head * hs) + e];
                  scores[j] = j > i ? -1e9 : dot / Math.Sqrt(hs);
               }

               var max = scores.Max();
               var exp = scores.Select(s => Math.Exp(s - max)).ToArray();
               var sum = exp.Sum();
               for (var j = 0; j < t; j++)
                  for (var e = 0; e < hs; e++)
                     ctx[i][(head * hs) + e] += exp[j] / sum * v[j][(head * hs) + e];
            }
         }

         var attnOut = MatMul(ctx, Get(StoriesNames.Block(b, "attn.wo")), d, d);
         var mid = Add(x, attnOut);

         var h2 = LayerNorm(mid, Get(StoriesNames.Block(b, "ln2.gain")), Get(StoriesNames.Block(b, "ln2.bias")));
         var pre = MatMul(h2, Get(StoriesNames.Block(b, "ffn.w1")), d, c.FeedForward);
         var b1 = Get(StoriesNames.Block(b, "ffn.b1"));
         var act = pre.Select(row => row.Select((value, j) => Gelu(value + b1[j])).ToArray()).ToArray();
         var down = MatMul(act, Get(StoriesNames.Block(b, "ffn.w2")), c.FeedForward, d);
         var b2 = Get(StoriesNames.Block(b, "ffn.b2"));
         x = Add(mid, down.Select(row => row.Select((value, j) => value + b2[j]).ToArray()).ToArray());
      }

      var final = LayerNorm(x, Get(StoriesNames.LnFGain), Get(StoriesNames.LnFBias));
      var logits = new double[t][];
      for (var i = 0; i < t; i++)
      {
         logits[i] = new double[c.Vocab];
         for (var vIndex = 0; vIndex < c.Vocab; vIndex++)
            for (var j = 0; j < d; j++)
               logits[i][vIndex] += final[i][j] * tokEmb[(vIndex * d) + j];
      }

      return logits;
   }

   /// <summary>Mean cross-entropy over a batch of windows (window after window).</summary>
   public static double Loss(StoriesSpec spec, double[] w, int[] tokens, int[] targets, int batch, int positions)
   {
      var total = 0.0;
      for (var window = 0; window < batch; window++)
      {
         var logits = Logits(spec, w, tokens[(window * positions)..((window + 1) * positions)]);
         for (var i = 0; i < positions; i++)
         {
            var row = logits[i];
            var max = row.Max();
            var logSum = Math.Log(row.Sum(v => Math.Exp(v - max)));
            total += logSum - (row[targets[(window * positions) + i]] - max);
         }
      }

      return total / (batch * positions);
   }

   public static double[] Softmax(double[] row)
   {
      var max = row.Max();
      var exp = row.Select(v => Math.Exp(v - max)).ToArray();
      var sum = exp.Sum();
      return exp.Select(e => e / sum).ToArray();
   }

   private static double[][] MatMul(double[][] a, double[] b, int rows, int cols)
   {
      var result = new double[a.Length][];
      for (var i = 0; i < a.Length; i++)
      {
         result[i] = new double[cols];
         for (var j = 0; j < cols; j++)
            for (var p = 0; p < rows; p++)
               result[i][j] += a[i][p] * b[(p * cols) + j];
      }

      return result;
   }

   private static double[][] Add(double[][] a, double[][] b) =>
      a.Select((row, i) => row.Select((v, j) => v + b[i][j]).ToArray()).ToArray();

   private static double[][] LayerNorm(double[][] x, double[] gain, double[] bias) =>
      x.Select(row =>
      {
         var mean = row.Average();
         var variance = row.Sum(v => (v - mean) * (v - mean)) / row.Length;
         var inv = 1.0 / Math.Sqrt(variance + Epsilon);
         return row.Select((v, j) => ((v - mean) * inv * gain[j]) + bias[j]).ToArray();
      }).ToArray();

   private static double Gelu(double x) =>
      0.5 * x * (1.0 + Math.Tanh(Math.Sqrt(2.0 / Math.PI) * (x + (0.044715 * x * x * x))));
}
