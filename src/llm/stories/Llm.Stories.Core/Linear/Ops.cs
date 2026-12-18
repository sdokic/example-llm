using System.Numerics;

namespace Llm.Stories.Core.Linear;

/// <summary>Elementwise and row-wise math of the stories model, forward and backward, writing into
/// caller-provided spans. Matrices are row-major. The variants match the tiny model's
/// <c>TensorOps</c>: LayerNorm with biased variance and epsilon 1e-5, GELU with the tanh
/// approximation. Every function sums in a fixed order, so the result never depends on threads.</summary>
public static class Ops
{
   public const float LayerNormEpsilon = 1e-5f;

   private const float GeluC = 0.7978845608028654f; // sqrt(2 / pi)
   private const float GeluK = 0.044715f;

   /// <summary>LayerNorm of each row of <paramref name="x"/> ([rows, d]), then gain and bias. Stores
   /// each row's mean and inverse standard deviation for the backward pass.</summary>
   public static void LayerNormForward(ReadOnlySpan<float> x, ReadOnlySpan<float> gain, ReadOnlySpan<float> bias,
      Span<float> y, Span<float> mean, Span<float> invStd, int rows, int d)
   {
      for (var r = 0; r < rows; r++)
      {
         var row = x.Slice(r * d, d);
         var m = 0f;
         foreach (var v in row)
            m += v;
         m /= d;

         var variance = 0f;
         foreach (var v in row)
            variance += (v - m) * (v - m);
         variance /= d;

         var inv = 1f / MathF.Sqrt(variance + LayerNormEpsilon);
         mean[r] = m;
         invStd[r] = inv;

         var output = y.Slice(r * d, d);
         for (var j = 0; j < d; j++)
            output[j] = ((row[j] - m) * inv * gain[j]) + bias[j];
      }
   }

   /// <summary>Backward of <see cref="LayerNormForward"/>. Writes the gradient of the input into
   /// <paramref name="dx"/> (overwritten) and adds to <paramref name="dGain"/> and
   /// <paramref name="dBias"/>. Rows are summed in order, one thread.</summary>
   public static void LayerNormBackward(ReadOnlySpan<float> dy, ReadOnlySpan<float> x, ReadOnlySpan<float> gain,
      ReadOnlySpan<float> mean, ReadOnlySpan<float> invStd, Span<float> dx, Span<float> dGain, Span<float> dBias, int rows, int d)
   {
      for (var r = 0; r < rows; r++)
      {
         var xr = x.Slice(r * d, d);
         var dyr = dy.Slice(r * d, d);
         var dxr = dx.Slice(r * d, d);
         var m = mean[r];
         var inv = invStd[r];

         var sumG = 0f;
         var sumGx = 0f;
         for (var j = 0; j < d; j++)
         {
            var xhat = (xr[j] - m) * inv;
            var g = dyr[j] * gain[j];
            sumG += g;
            sumGx += g * xhat;
            dGain[j] += dyr[j] * xhat;
            dBias[j] += dyr[j];
         }

         var meanG = sumG / d;
         var meanGx = sumGx / d;
         for (var j = 0; j < d; j++)
         {
            var xhat = (xr[j] - m) * inv;
            dxr[j] = inv * ((dyr[j] * gain[j]) - meanG - (xhat * meanGx));
         }
      }
   }

   public static float Gelu(float x) => 0.5f * x * (1f + MathF.Tanh(GeluC * (x + (GeluK * x * x * x))));

   /// <summary>Derivative of <see cref="Gelu"/>.</summary>
   public static float GeluDerivative(float x)
   {
      var t = MathF.Tanh(GeluC * (x + (GeluK * x * x * x)));
      return (0.5f * (1f + t)) + (0.5f * x * (1f - (t * t)) * GeluC * (1f + (3f * GeluK * x * x)));
   }

   public static void GeluForward(ReadOnlySpan<float> pre, Span<float> act)
   {
      for (var i = 0; i < pre.Length; i++)
         act[i] = Gelu(pre[i]);
   }

   /// <summary><c>dPre = dAct * gelu'(pre)</c>.</summary>
   public static void GeluBackward(ReadOnlySpan<float> dAct, ReadOnlySpan<float> pre, Span<float> dPre)
   {
      for (var i = 0; i < pre.Length; i++)
         dPre[i] = dAct[i] * GeluDerivative(pre[i]);
   }

   /// <summary>Adds <paramref name="bias"/> (length <paramref name="cols"/>) to every row.</summary>
   public static void AddBias(Span<float> x, ReadOnlySpan<float> bias, int rows, int cols)
   {
      for (var r = 0; r < rows; r++)
      {
         var row = x.Slice(r * cols, cols);
         for (var j = 0; j < cols; j++)
            row[j] += bias[j];
      }
   }

   /// <summary><c>grad[j] += sum over rows of dy[r, j]</c>, rows in order.</summary>
   public static void SumRowsInto(ReadOnlySpan<float> dy, Span<float> grad, int rows, int cols)
   {
      for (var r = 0; r < rows; r++)
      {
         var row = dy.Slice(r * cols, cols);
         for (var j = 0; j < cols; j++)
            grad[j] += row[j];
      }
   }

   public static void Add(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> sum)
   {
      for (var i = 0; i < a.Length; i++)
         sum[i] = a[i] + b[i];
   }

   /// <summary><c>x[r] = tokEmb[token[r]] + posEmb[r mod T]</c>.</summary>
   public static void EmbedGather(ReadOnlySpan<int> tokens, ReadOnlySpan<float> tokEmb, ReadOnlySpan<float> posEmb,
      Span<float> x, int positions, int d)
   {
      for (var r = 0; r < tokens.Length; r++)
      {
         var tok = tokEmb.Slice(tokens[r] * d, d);
         var pos = posEmb.Slice(r % positions * d, d);
         var row = x.Slice(r * d, d);
         for (var j = 0; j < d; j++)
            row[j] = tok[j] + pos[j];
      }
   }

   /// <summary>Adds each row of <paramref name="dx"/> to the token row and the position row it came
   /// from. Rows are processed in order on one thread, so repeated tokens sum identically every time.</summary>
   public static void EmbedScatter(ReadOnlySpan<int> tokens, ReadOnlySpan<float> dx, Span<float> dTokEmb, Span<float> dPosEmb,
      int positions, int d)
   {
      for (var r = 0; r < tokens.Length; r++)
      {
         var row = dx.Slice(r * d, d);
         var tok = dTokEmb.Slice(tokens[r] * d, d);
         var pos = dPosEmb.Slice(r % positions * d, d);
         for (var j = 0; j < d; j++)
         {
            tok[j] += row[j];
            pos[j] += row[j];
         }
      }
   }

   /// <summary>Dot product with a fixed summation order (vector lanes, then a scalar tail).</summary>
   public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
   {
      var w = Vector<float>.Count;
      var sum = Vector<float>.Zero;
      var i = 0;
      for (; i + w <= a.Length; i += w)
         sum += new Vector<float>(a.Slice(i, w)) * new Vector<float>(b.Slice(i, w));

      var result = Vector.Sum(sum);
      for (; i < a.Length; i++)
         result += a[i] * b[i];
      return result;
   }

   /// <summary><c>y += alpha * x</c>.</summary>
   public static void Axpy(float alpha, ReadOnlySpan<float> x, Span<float> y)
   {
      var w = Vector<float>.Count;
      var scale = new Vector<float>(alpha);
      var i = 0;
      for (; i + w <= x.Length; i += w)
         (new Vector<float>(y.Slice(i, w)) + (scale * new Vector<float>(x.Slice(i, w)))).CopyTo(y.Slice(i, w));
      for (; i < x.Length; i++)
         y[i] += alpha * x[i];
   }

   /// <summary>Softmax of one row, with the maximum subtracted first.</summary>
   public static void SoftmaxRow(ReadOnlySpan<float> input, Span<float> output)
   {
      var max = float.NegativeInfinity;
      foreach (var v in input)
         max = MathF.Max(max, v);

      var sum = 0f;
      for (var i = 0; i < input.Length; i++)
      {
         output[i] = MathF.Exp(input[i] - max);
         sum += output[i];
      }

      for (var i = 0; i < output.Length; i++)
         output[i] /= sum;
   }

   /// <summary>Mean cross-entropy over <paramref name="rows"/> rows of logits, with softmax and the
   /// loss fused: <c>loss = -(1/N) * sum log p[target]</c>. When <paramref name="dLogits"/> is not
   /// empty it receives the gradient with respect to the logits, <c>(p - onehot) / N</c>. The loss is
   /// summed in <see langword="double"/>, rows in order.</summary>
   public static double SoftmaxCrossEntropy(ReadOnlySpan<float> logits, ReadOnlySpan<int> targets, int rows, int vocab, Span<float> dLogits)
   {
      CheckTargets(targets, rows, vocab);
      var inverseRows = 1f / rows;
      var total = 0.0;
      for (var r = 0; r < rows; r++)
         total += RowLoss(logits.Slice(r * vocab, vocab), targets[r], dLogits.IsEmpty ? [] : dLogits.Slice(r * vocab, vocab), inverseRows);
      return total / rows;
   }

   /// <summary>Same result as the span version (bit for bit), with the rows spread over threads: each
   /// row's loss is computed independently and the row losses are added in order afterwards.</summary>
   public static double SoftmaxCrossEntropyParallel(float[] logits, int[] targets, int rows, int vocab, float[]? dLogits)
   {
      CheckTargets(targets, rows, vocab);
      var inverseRows = 1f / rows;
      var losses = new double[rows];

      void Chunk(int chunk)
      {
         var end = Math.Min(rows, (chunk + 1) * RowChunk);
         for (var r = chunk * RowChunk; r < end; r++)
            losses[r] = RowLoss(logits.AsSpan(r * vocab, vocab), targets[r], dLogits is null ? [] : dLogits.AsSpan(r * vocab, vocab), inverseRows);
      }

      var chunks = (rows + RowChunk - 1) / RowChunk;
      if ((long)rows * vocab < ParallelElements)
      {
         for (var c = 0; c < chunks; c++)
            Chunk(c);
      }
      else
      {
         Parallel.For(0, chunks, Chunk);
      }

      var total = 0.0;
      foreach (var loss in losses)
         total += loss;
      return total / rows;
   }

   /// <summary>GELU over the first <paramref name="count"/> values, spread over threads for large inputs
   /// (elementwise, so the result never depends on how the work is split).</summary>
   public static void GeluForward(float[] pre, float[] act, int count) =>
      ForChunks(count, (start, end) => GeluForward(pre.AsSpan(start, end - start), act.AsSpan(start, end - start)));

   public static void GeluBackward(float[] dAct, float[] pre, float[] dPre, int count) =>
      ForChunks(count, (start, end) => GeluBackward(dAct.AsSpan(start, end - start), pre.AsSpan(start, end - start), dPre.AsSpan(start, end - start)));

   private const int RowChunk = 32;
   private const int ParallelElements = 1 << 16;
   private const int ElementChunk = 1 << 14;

   private static void ForChunks(int count, Action<int, int> body)
   {
      if (count < ParallelElements)
      {
         body(0, count);
         return;
      }

      var chunks = (count + ElementChunk - 1) / ElementChunk;
      Parallel.For(0, chunks, c => body(c * ElementChunk, Math.Min(count, (c + 1) * ElementChunk)));
   }

   private static void CheckTargets(ReadOnlySpan<int> targets, int rows, int vocab)
   {
      if (targets.Length < rows)
         throw new ArgumentException($"Expected {rows} targets, got {targets.Length}.", nameof(targets));
      for (var r = 0; r < rows; r++)
         if ((uint)targets[r] >= (uint)vocab)
            throw new ArgumentOutOfRangeException(nameof(targets), targets[r], $"Target {r} is outside the vocabulary of {vocab}.");
   }

   /// <summary>Loss of one row (<c>log sum exp - logit[target]</c>) and, when <paramref name="grad"/> is
   /// not empty, its gradient <c>(p - onehot) * inverseRows</c>. One pass of exponentials.</summary>
   private static double RowLoss(ReadOnlySpan<float> row, int target, Span<float> grad, float inverseRows)
   {
      var max = float.NegativeInfinity;
      foreach (var v in row)
         max = MathF.Max(max, v);

      var sum = 0.0;
      if (grad.IsEmpty)
      {
         for (var j = 0; j < row.Length; j++)
            sum += MathF.Exp(row[j] - max);
      }
      else
      {
         for (var j = 0; j < row.Length; j++)
         {
            var e = MathF.Exp(row[j] - max);
            grad[j] = e;
            sum += e;
         }

         var scale = (float)(inverseRows / sum);
         for (var j = 0; j < row.Length; j++)
            grad[j] *= scale;
         grad[target] -= inverseRows;
      }

      return Math.Log(sum) - (row[target] - max);
   }
}
