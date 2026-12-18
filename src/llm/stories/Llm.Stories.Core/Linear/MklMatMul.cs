using MKLNET;

namespace Llm.Stories.Core.Linear;

/// <summary>Native implementation: single-precision <c>sgemm</c> from Intel oneMKL through the
/// MKL.NET wrapper. Only created through <see cref="TryCreate"/>, which checks that the native
/// library loads. oneMKL sizes its own thread pool (all cores by default), so the managed
/// implementation's thread count does not apply here.</summary>
public sealed class MklMatMul : IMatMul
{
   private MklMatMul()
   {
   }

   public string Name => "mkl";

   /// <summary>Returns an instance when the native library loads and gives the right answer for a
   /// 2x2 product, otherwise null (missing DLL, wrong architecture, unsupported OS).</summary>
   public static MklMatMul? TryCreate()
   {
      try
      {
         var probe = new MklMatMul();
         float[] a = [1, 2, 3, 4];
         float[] b = [5, 6, 7, 8];
         var c = new float[4];
         probe.Multiply(a, b, c, 2, 2, 2);
         return c is [19f, 22f, 43f, 50f] ? probe : null;
      }
      catch (Exception e) when (e is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or TypeInitializationException or PlatformNotSupportedException)
      {
         return null;
      }
   }

   public void Multiply(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, k * n);
      Blas.gemm(Layout.RowMajor, Trans.No, Trans.No, m, n, k, 1f, a.Span, k, b.Span, n, accumulate ? 1f : 0f, c.Span, n);
   }

   public void MultiplyBT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, n * k);
      Blas.gemm(Layout.RowMajor, Trans.No, Trans.Yes, m, n, k, 1f, a.Span, k, b.Span, k, accumulate ? 1f : 0f, c.Span, n);
   }

   public void MultiplyAT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, k * m, k * n);
      Blas.gemm(Layout.RowMajor, Trans.Yes, Trans.No, m, n, k, 1f, a.Span, m, b.Span, n, accumulate ? 1f : 0f, c.Span, n);
   }
}
