namespace Llm.Core.Tensors;

/// <summary>Math used by the model. Every method returns a new tensor.</summary>
public static class TensorOps
{
   /// <summary>Value written to masked attention scores. Finite so traces stay valid JSON;
   /// softmax turns it into exactly 0.</summary>
   public const float MaskedScore = -1e9f;

   public const float LayerNormEpsilon = 1e-5f;

   public static Tensor MatMul(Tensor a, Tensor b)
   {
      if (a.Cols != b.Rows)
      {
         throw new ArgumentException($"Cannot multiply [{a.Rows}x{a.Cols}] by [{b.Rows}x{b.Cols}].");
      }

      var result = new Tensor([a.Rows, b.Cols]);
      for (var i = 0; i < a.Rows; i++)
      {
         for (var j = 0; j < b.Cols; j++)
         {
            var sum = 0f;
            for (var k = 0; k < a.Cols; k++)
            {
               sum += a[i, k] * b[k, j];
            }

            result[i, j] = sum;
         }
      }

      return result;
   }

   public static Tensor Transpose(Tensor a)
   {
      var result = new Tensor([a.Cols, a.Rows]);
      for (var i = 0; i < a.Rows; i++)
      {
         for (var j = 0; j < a.Cols; j++)
         {
            result[j, i] = a[i, j];
         }
      }

      return result;
   }

   public static Tensor Add(Tensor a, Tensor b)
   {
      if (!a.SameShape(b))
      {
         throw new ArgumentException("Tensors must have the same shape.");
      }

      var result = new Tensor(a.Shape);
      for (var i = 0; i < a.Length; i++)
      {
         result.Data[i] = a.Data[i] + b.Data[i];
      }

      return result;
   }

   /// <summary>Adds a bias vector of length Cols to every row.</summary>
   public static Tensor AddBias(Tensor a, Tensor bias)
   {
      if (bias.Rank != 1 || bias.Length != a.Cols)
      {
         throw new ArgumentException("Bias must be a vector with one value per column.");
      }

      var result = new Tensor(a.Shape);
      for (var i = 0; i < a.Rows; i++)
      {
         for (var j = 0; j < a.Cols; j++)
         {
            result[i, j] = a[i, j] + bias.Data[j];
         }
      }

      return result;
   }

   public static Tensor Scale(Tensor a, float factor)
   {
      var result = new Tensor(a.Shape);
      for (var i = 0; i < a.Length; i++)
      {
         result.Data[i] = a.Data[i] * factor;
      }

      return result;
   }

   /// <summary>Softmax over each row, with the row maximum subtracted first for stability.</summary>
   public static Tensor Softmax(Tensor a)
   {
      var result = new Tensor(a.Shape);
      for (var i = 0; i < a.Rows; i++)
      {
         SoftmaxInto(a.Row(i), result.Row(i));
      }

      return result;
   }

   public static float[] Softmax(ReadOnlySpan<float> values)
   {
      var result = new float[values.Length];
      SoftmaxInto(values, result);
      return result;
   }

   private static void SoftmaxInto(ReadOnlySpan<float> input, Span<float> output)
   {
      var max = float.NegativeInfinity;
      foreach (var v in input)
      {
         max = MathF.Max(max, v);
      }

      var sum = 0f;
      for (var i = 0; i < input.Length; i++)
      {
         output[i] = MathF.Exp(input[i] - max);
         sum += output[i];
      }

      for (var i = 0; i < output.Length; i++)
      {
         output[i] /= sum;
      }
   }

   /// <summary>Layer normalization of each row (biased variance), then gain and bias.</summary>
   public static Tensor LayerNorm(Tensor x, Tensor gain, Tensor bias, float epsilon = LayerNormEpsilon)
   {
      if (gain.Length != x.Cols || bias.Length != x.Cols)
      {
         throw new ArgumentException("Gain and bias must have one value per column.");
      }

      var result = new Tensor(x.Shape);
      for (var i = 0; i < x.Rows; i++)
      {
         var row = x.Row(i);
         var mean = 0f;
         foreach (var v in row)
         {
            mean += v;
         }

         mean /= row.Length;

         var variance = 0f;
         foreach (var v in row)
         {
            variance += (v - mean) * (v - mean);
         }

         variance /= row.Length;

         var inv = 1f / MathF.Sqrt(variance + epsilon);
         for (var j = 0; j < row.Length; j++)
         {
            result[i, j] = ((row[j] - mean) * inv * gain.Data[j]) + bias.Data[j];
         }
      }

      return result;
   }

   /// <summary>GELU, tanh approximation.</summary>
   public static Tensor Gelu(Tensor a)
   {
      const float c = 0.7978845608028654f; // sqrt(2 / pi)
      var result = new Tensor(a.Shape);
      for (var i = 0; i < a.Length; i++)
      {
         var x = a.Data[i];
         result.Data[i] = 0.5f * x * (1f + MathF.Tanh(c * (x + (0.044715f * x * x * x))));
      }

      return result;
   }

   /// <summary>Replaces scores above the diagonal (future positions) with <see cref="MaskedScore"/>.</summary>
   public static Tensor CausalMask(Tensor scores)
   {
      if (scores.Rows != scores.Cols)
      {
         throw new ArgumentException("Scores must be square.");
      }

      var result = scores.Clone();
      for (var i = 0; i < result.Rows; i++)
      {
         for (var j = i + 1; j < result.Cols; j++)
         {
            result[i, j] = MaskedScore;
         }
      }

      return result;
   }

   public static Tensor SliceColumns(Tensor a, int start, int count)
   {
      if (start < 0 || count <= 0 || start + count > a.Cols)
      {
         throw new ArgumentOutOfRangeException(nameof(start), "Column range is outside the tensor.");
      }

      var result = new Tensor([a.Rows, count]);
      for (var i = 0; i < a.Rows; i++)
      {
         a.Row(i).Slice(start, count).CopyTo(result.Row(i));
      }

      return result;
   }

   public static Tensor ConcatColumns(IReadOnlyList<Tensor> parts)
   {
      var rows = parts[0].Rows;
      var cols = parts.Sum(p => p.Cols);
      var result = new Tensor([rows, cols]);
      for (var i = 0; i < rows; i++)
      {
         var offset = 0;
         foreach (var p in parts)
         {
            p.Row(i).CopyTo(result.Row(i).Slice(offset));
            offset += p.Cols;
         }
      }

      return result;
   }

   /// <summary>Copies the listed rows of a table into a new [ids.Count x Cols] tensor.</summary>
   public static Tensor GatherRows(Tensor table, IReadOnlyList<int> ids)
   {
      var result = new Tensor([ids.Count, table.Cols]);
      for (var i = 0; i < ids.Count; i++)
      {
         if (ids[i] < 0 || ids[i] >= table.Rows)
         {
            throw new ArgumentOutOfRangeException(nameof(ids), ids[i], "Row index is outside the table.");
         }

         table.Row(ids[i]).CopyTo(result.Row(i));
      }

      return result;
   }
}
