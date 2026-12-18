namespace Llm.Stories.Core.Linear;

/// <summary>Triple-loop reference. Slow and obvious on purpose: tests compare the other
/// implementations against it. Sums in <see langword="double"/> so it is the more accurate
/// side of every comparison.</summary>
public sealed class ReferenceMatMul : IMatMul
{
   public string Name => "reference";

   public void Multiply(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, k * n);
      var sa = a.Span;
      var sb = b.Span;
      var sc = c.Span;
      for (var i = 0; i < m; i++)
         for (var j = 0; j < n; j++)
         {
            double sum = 0;
            for (var p = 0; p < k; p++)
               sum += (double)sa[i * k + p] * sb[p * n + j];
            Put(sc, i * n + j, sum, accumulate);
         }
   }

   public void MultiplyBT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, n * k);
      var sa = a.Span;
      var sb = b.Span;
      var sc = c.Span;
      for (var i = 0; i < m; i++)
         for (var j = 0; j < n; j++)
         {
            double sum = 0;
            for (var p = 0; p < k; p++)
               sum += (double)sa[i * k + p] * sb[j * k + p];
            Put(sc, i * n + j, sum, accumulate);
         }
   }

   public void MultiplyAT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, k * m, k * n);
      var sa = a.Span;
      var sb = b.Span;
      var sc = c.Span;
      for (var i = 0; i < m; i++)
         for (var j = 0; j < n; j++)
         {
            double sum = 0;
            for (var p = 0; p < k; p++)
               sum += (double)sa[p * m + i] * sb[p * n + j];
            Put(sc, i * n + j, sum, accumulate);
         }
   }

   private static void Put(Span<float> c, int index, double sum, bool accumulate) =>
      c[index] = accumulate ? c[index] + (float)sum : (float)sum;
}
