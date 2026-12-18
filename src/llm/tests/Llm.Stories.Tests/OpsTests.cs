using Llm.Stories.Core.Linear;

namespace Llm.Stories.Tests;

public class OpsTests
{
   [Fact]
   public void LayerNormMatchesAHandComputedRow()
   {
      // Row [1,2,3,4]: mean 2.5, biased variance 1.25, so (x - mean) / sqrt(1.25 + 1e-5).
      float[] x = [1, 2, 3, 4];
      var y = new float[4];
      var mean = new float[1];
      var inv = new float[1];
      Ops.LayerNormForward(x, [1, 1, 1, 1], [0, 0, 0, 0], y, mean, inv, 1, 4);

      Assert.Equal(2.5f, mean[0]);
      var scale = 1 / Math.Sqrt(1.25 + 1e-5);
      Assert.Equal(scale, inv[0], 5);
      float[] expected = [(float)(-1.5 * scale), (float)(-0.5 * scale), (float)(0.5 * scale), (float)(1.5 * scale)];
      for (var i = 0; i < 4; i++)
         Assert.Equal(expected[i], y[i], 5);

      // Gain and bias are applied after normalizing.
      Ops.LayerNormForward(x, [2, 2, 2, 2], [10, 10, 10, 10], y, mean, inv, 1, 4);
      Assert.Equal((2 * expected[0]) + 10, y[0], 4);
   }

   [Fact]
   public void GeluMatchesKnownValues()
   {
      Assert.Equal(0f, Ops.Gelu(0f));
      Assert.Equal(0.841192f, Ops.Gelu(1f), 5);
      Assert.Equal(-0.158808f, Ops.Gelu(-1f), 5);
      Assert.Equal(2.99636f, Ops.Gelu(3f), 4);
      Assert.Equal(-0.00363602f, Ops.Gelu(-3f), 5);
   }

   [Fact]
   public void SoftmaxMatchesKnownValuesAndIsStableForLargeInputs()
   {
      var p = new float[3];
      Ops.SoftmaxRow([1, 2, 3], p);
      Assert.Equal(0.0900306f, p[0], 5);
      Assert.Equal(0.2447285f, p[1], 5);
      Assert.Equal(0.6652410f, p[2], 5);

      Ops.SoftmaxRow([1000, 1001, 1002], p);
      Assert.Equal(0.6652410f, p[2], 5);
      Assert.Equal(1f, p.Sum(), 5);
   }

   [Fact]
   public void CrossEntropyOfUniformLogitsIsLogOfTheVocabulary()
   {
      var grad = new float[2 * 4];
      var loss = Ops.SoftmaxCrossEntropy(new float[8], [1, 3], 2, 4, grad);

      Assert.Equal(Math.Log(4), loss, 6);
      // (p - onehot) / N with N = 2 rows: 0.25/2 off target, (0.25 - 1)/2 on target.
      Assert.Equal(0.125f, grad[0], 6);
      Assert.Equal(-0.375f, grad[1], 6);
      Assert.Equal(-0.375f, grad[7], 6);
      Assert.Equal(0f, grad.Sum(), 6);
   }

   [Fact]
   public void ParallelCrossEntropyAndGeluGiveTheSameBitsAsTheSerialVersions()
   {
      // Large enough to take the multi-threaded path (more than 65,536 values).
      const int rows = 100, vocab = 900;
      var random = new Random(4);
      var logits = Enumerable.Range(0, rows * vocab).Select(_ => (float)((random.NextDouble() * 12) - 6)).ToArray();
      var targets = Enumerable.Range(0, rows).Select(_ => random.Next(vocab)).ToArray();

      var serialGrad = new float[rows * vocab];
      var parallelGrad = new float[rows * vocab];
      var serial = Ops.SoftmaxCrossEntropy(logits.AsSpan(), targets.AsSpan(), rows, vocab, serialGrad);
      var parallel = Ops.SoftmaxCrossEntropyParallel(logits, targets, rows, vocab, parallelGrad);

      Assert.Equal(serial, parallel);
      Assert.True(serialGrad.AsSpan().SequenceEqual(parallelGrad));
      Assert.Equal(serial, Ops.SoftmaxCrossEntropyParallel(logits, targets, rows, vocab, null));

      var serialAct = new float[logits.Length];
      var parallelAct = new float[logits.Length];
      Ops.GeluForward(logits.AsSpan(), serialAct);
      Ops.GeluForward(logits, parallelAct, logits.Length);
      Assert.True(serialAct.AsSpan().SequenceEqual(parallelAct));

      var serialD = new float[logits.Length];
      var parallelD = new float[logits.Length];
      Ops.GeluBackward(serialAct, logits, serialD);
      Ops.GeluBackward(parallelAct, logits, parallelD, logits.Length);
      Assert.True(serialD.AsSpan().SequenceEqual(parallelD));
   }

   [Fact]
   public void CrossEntropyIsLowForAConfidentCorrectPrediction()
   {
      Assert.True(Ops.SoftmaxCrossEntropy([10, 0, 0], [0], 1, 3, []) < 1e-3);
      Assert.True(Ops.SoftmaxCrossEntropy([10, 0, 0], [1], 1, 3, []) > 9);
      Assert.Throws<ArgumentOutOfRangeException>(() => Ops.SoftmaxCrossEntropy([1, 2, 3], [3], 1, 3, []));
   }

   [Fact]
   public void GeluDerivativeMatchesADoublePrecisionDifference()
   {
      static double G(double x) => 0.5 * x * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (x + (0.044715 * x * x * x))));

      foreach (var x in new[] { -4.0, -2.0, -0.7, -0.01, 0.0, 0.3, 1.0, 2.5, 5.0 })
      {
         const double e = 1e-6;
         var numeric = (G(x + e) - G(x - e)) / (2 * e);
         Assert.Equal(numeric, Ops.GeluDerivative((float)x), 4);
      }
   }

   [Fact]
   public void GeluBackwardMultipliesByTheDerivative()
   {
      float[] pre = [-1, 0.5f, 2];
      float[] dAct = [2, -3, 0.5f];
      var dPre = new float[3];
      Ops.GeluBackward(dAct, pre, dPre);
      for (var i = 0; i < 3; i++)
         Assert.Equal(dAct[i] * Ops.GeluDerivative(pre[i]), dPre[i]);
   }

   [Fact]
   public void LayerNormBackwardMatchesADoublePrecisionDifferenceOfItsOwnForward()
   {
      const int rows = 3, d = 5;
      var random = new Random(1);
      double[] Fill(int n) => [.. Enumerable.Range(0, n).Select(_ => (random.NextDouble() * 2) - 1)];
      var x = Fill(rows * d);
      var gain = Fill(d).Select(v => 1 + (0.3 * v)).ToArray();
      var bias = Fill(d);
      var weightsOfLoss = Fill(rows * d); // loss = sum r * y

      double Loss(double[] xs, double[] gs, double[] bs)
      {
         var total = 0.0;
         for (var r = 0; r < rows; r++)
         {
            var row = xs.AsSpan(r * d, d);
            var mean = row.ToArray().Average();
            var variance = row.ToArray().Sum(v => (v - mean) * (v - mean)) / d;
            var inv = 1 / Math.Sqrt(variance + 1e-5);
            for (var j = 0; j < d; j++)
               total += weightsOfLoss[(r * d) + j] * ((((row[j] - mean) * inv) * gs[j]) + bs[j]);
         }

         return total;
      }

      var xf = x.Select(v => (float)v).ToArray();
      var y = new float[rows * d];
      var meanOut = new float[rows];
      var invOut = new float[rows];
      var gainF = gain.Select(v => (float)v).ToArray();
      Ops.LayerNormForward(xf, gainF, bias.Select(v => (float)v).ToArray(), y, meanOut, invOut, rows, d);

      var dx = new float[rows * d];
      var dGain = new float[d];
      var dBias = new float[d];
      Ops.LayerNormBackward(weightsOfLoss.Select(v => (float)v).ToArray(), xf, gainF, meanOut, invOut, dx, dGain, dBias, rows, d);

      const double e = 1e-6;
      double Numeric(double[] arr, int index, Func<double[], double> loss)
      {
         var original = arr[index];
         arr[index] = original + e;
         var plus = loss(arr);
         arr[index] = original - e;
         var minus = loss(arr);
         arr[index] = original;
         return (plus - minus) / (2 * e);
      }

      for (var i = 0; i < rows * d; i++)
         Assert.Equal(Numeric(x, i, a => Loss(a, gain, bias)), dx[i], 4);
      for (var j = 0; j < d; j++)
      {
         Assert.Equal(Numeric(gain, j, a => Loss(x, a, bias)), dGain[j], 4);
         Assert.Equal(Numeric(bias, j, a => Loss(x, gain, a)), dBias[j], 4);
      }
   }

   [Fact]
   public void EmbedGatherAndScatterAreTransposesOfEachOther()
   {
      const int d = 3, positions = 2;
      float[] tok = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];  // 4 tokens
      float[] pos = [10, 20, 30, 40, 50, 60];               // 2 positions
      int[] tokens = [2, 0, 2, 3];                          // two windows of 2

      var x = new float[4 * d];
      Ops.EmbedGather(tokens, tok, pos, x, positions, d);
      Assert.Equal([13f, 23f, 33f, 41f, 51f, 61f, 13f, 23f, 33f, 44f, 54f, 64f], x);

      var dTok = new float[4 * d];
      var dPos = new float[positions * d];
      Ops.EmbedScatter(tokens, x, dTok, dPos, positions, d);
      Assert.Equal([41f, 51f, 61f, 0f, 0f, 0f, 26f, 46f, 66f, 44f, 54f, 64f], dTok);   // token 2 appears twice: sums
      Assert.Equal([26f, 46f, 66f, 85f, 105f, 125f], dPos);   // positions 0 and 1 each sum two rows
   }

   [Theory]
   [InlineData(1)]
   [InlineData(7)]
   [InlineData(8)]
   [InlineData(9)]
   [InlineData(16)]
   [InlineData(37)]
   public void DotAndAxpyHandleEveryLengthIncludingTheVectorTail(int length)
   {
      var random = new Random(length);
      var a = Enumerable.Range(0, length).Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray();
      var b = Enumerable.Range(0, length).Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray();

      Assert.Equal(a.Zip(b, (x, y) => (double)x * y).Sum(), Ops.Dot(a, b), 4);

      var y2 = (float[])b.Clone();
      Ops.Axpy(0.5f, a, y2);
      for (var i = 0; i < length; i++)
         Assert.Equal(b[i] + (0.5f * a[i]), y2[i], 5);
   }

   [Fact]
   public void SumRowsAndAddBiasWork()
   {
      float[] dy = [1, 2, 3, 4, 5, 6];
      var grad = new float[3];
      Ops.SumRowsInto(dy, grad, 2, 3);
      Assert.Equal([5f, 7f, 9f], grad);
      Ops.SumRowsInto(dy, grad, 2, 3);
      Assert.Equal([10f, 14f, 18f], grad);   // adds, does not overwrite

      var x = (float[])dy.Clone();
      Ops.AddBias(x, [10, 20, 30], 2, 3);
      Assert.Equal([11f, 22f, 33f, 14f, 25f, 36f], x);
   }
}
