using Llm.Stories.Core.Linear;

namespace Llm.Stories.Tests;

public class MatMulTests
{
   // Float sums in a different order differ by rounding; with inputs in [-1, 1] and k up to a few
   // hundred, 1e-4 relative to the size of the terms is generous and still catches a wrong index.
   private const float Tolerance = 1e-4f;

   public enum Form { AB, ABt, AtB }

   public static IEnumerable<object[]> Shapes()
   {
      (int m, int k, int n)[] shapes =
      [
         (1, 1, 1), (4, 4, 4), (8, 8, 8), (16, 16, 16), (17, 13, 19), (33, 65, 31),
         (1, 37, 50), (50, 37, 1), (1, 1, 40), (40, 1, 1), (3, 129, 7),
         (64, 64, 64), (100, 33, 130), (257, 31, 65), (5, 200, 48),
      ];

      foreach (var form in Enum.GetValues<Form>())
         foreach (var (m, k, n) in shapes)
            yield return [form, m, k, n];
   }

   [Theory]
   [MemberData(nameof(Shapes))]
   public void ManagedEqualsReference(Form form, int m, int k, int n)
   {
      Assert.All([1, 3], threads => Compare(new ManagedMatMul(threads), form, m, k, n, accumulate: false));
   }

   [Theory]
   [MemberData(nameof(Shapes))]
   public void ManagedAccumulatesIntoOutput(Form form, int m, int k, int n)
   {
      Compare(new ManagedMatMul(2), form, m, k, n, accumulate: true);
   }

   [Theory]
   [MemberData(nameof(Shapes))]
   public void NativeEqualsReferenceWhenAvailable(Form form, int m, int k, int n)
   {
      // The native library is optional: on a machine without it this test has nothing to compare.
      var mkl = MklMatMul.TryCreate();
      if (mkl is null)
         return;

      Compare(mkl, form, m, k, n, accumulate: false);
      Compare(mkl, form, m, k, n, accumulate: true);
   }

   [Fact]
   public void NativeDoesNotModifyInputsAndOverwritesGarbage()
   {
      var mkl = MklMatMul.TryCreate();
      if (mkl is null)
         return;

      var (m, k, n) = (37, 29, 53);
      var (a, b, _) = Inputs(Form.AB, m, k, n, seed: 3);
      var a0 = a.ToArray();
      var b0 = b.ToArray();
      var c = new float[m * n];
      Array.Fill(c, float.NaN);
      mkl.Multiply(a, b, c, m, k, n);
      var expected = new float[m * n];
      new ReferenceMatMul().Multiply(a, b, expected, m, k, n);

      Assert.Equal(a0, a);
      Assert.Equal(b0, b);
      AssertClose(expected, c, k);
   }

   [Theory]
   [InlineData(Form.AB)]
   [InlineData(Form.ABt)]
   [InlineData(Form.AtB)]
   public void LargeShapeRunsInParallelAndMatches(Form form)
   {
      // Large enough to pass the parallel threshold and cross several output tiles.
      Compare(new ManagedMatMul(4), form, 150, 90, 200, accumulate: false);
   }

   [Fact]
   public void ReferenceMatchesAHandComputedProduct()
   {
      // A = [[1,2,3],[4,5,6]], B = [[7,8],[9,10],[11,12]]
      float[] a = [1, 2, 3, 4, 5, 6];
      float[] b = [7, 8, 9, 10, 11, 12];
      var c = new float[4];
      new ReferenceMatMul().Multiply(a, b, c, 2, 3, 2);
      Assert.Equal([58f, 64f, 139f, 154f], c);

      // A·Bᵀ with B stored as [n,k]: B' = [[7,9,11],[8,10,12]].
      float[] bt = [7, 9, 11, 8, 10, 12];
      new ReferenceMatMul().MultiplyBT(a, bt, c, 2, 3, 2);
      Assert.Equal([58f, 64f, 139f, 154f], c);

      // Aᵀ·B with A stored as [k,m]: A' = [[1,4],[2,5],[3,6]].
      float[] at = [1, 4, 2, 5, 3, 6];
      new ReferenceMatMul().MultiplyAT(at, b, c, 2, 3, 2);
      Assert.Equal([58f, 64f, 139f, 154f], c);
   }

   [Theory]
   [InlineData(Form.AB)]
   [InlineData(Form.ABt)]
   [InlineData(Form.AtB)]
   public void InputsAreNotModified(Form form)
   {
      var (m, k, n) = (37, 29, 53);
      var (a, b, _) = Inputs(form, m, k, n, seed: 5);
      var a0 = a.ToArray();
      var b0 = b.ToArray();
      var c = new float[m * n];

      foreach (var impl in new IMatMul[] { new ReferenceMatMul(), new ManagedMatMul(3) })
      {
         Run(impl, form, a, b, c, m, k, n, accumulate: false);
         Assert.Equal(a0, a);
         Assert.Equal(b0, b);
      }
   }

   [Theory]
   [InlineData(Form.AB)]
   [InlineData(Form.ABt)]
   [InlineData(Form.AtB)]
   public void GarbageInOutputIsOverwritten(Form form)
   {
      var (m, k, n) = (21, 17, 35);
      var (a, b, _) = Inputs(form, m, k, n, seed: 9);
      var expected = new float[m * n];
      Run(new ReferenceMatMul(), form, a, b, expected, m, k, n, accumulate: false);

      var c = new float[m * n];
      Array.Fill(c, float.NaN);
      Run(new ManagedMatMul(2), form, a, b, c, m, k, n, accumulate: false);
      AssertClose(expected, c, k);
   }

   [Fact]
   public void SpecialValuesPropagateLikeTheReference()
   {
      // Zeros and large magnitudes: no special-casing in the kernels may change the result.
      var (m, k, n) = (9, 20, 33);
      var a = new float[m * k];
      var b = new float[k * n];
      for (var i = 0; i < a.Length; i++)
         a[i] = i % 3 == 0 ? 0f : (i % 3 == 1 ? 1e3f : -1e-3f);
      for (var i = 0; i < b.Length; i++)
         b[i] = i % 5 == 0 ? 0f : (i % 2 == 0 ? 1e3f : -1e-3f);

      var expected = new float[m * n];
      var actual = new float[m * n];
      new ReferenceMatMul().Multiply(a, b, expected, m, k, n);
      new ManagedMatMul(2).Multiply(a, b, actual, m, k, n);
      AssertClose(expected, actual, k, scale: 1e3f * 1e3f);
   }

   [Fact]
   public void BadArgumentsAreRejected()
   {
      var impl = new ManagedMatMul(1);
      var small = new float[4];

      Assert.Throws<ArgumentOutOfRangeException>(() => impl.Multiply(small, small, small, 0, 2, 2));
      Assert.Throws<ArgumentException>(() => impl.Multiply(small, small, small, 3, 2, 2));
      Assert.Throws<ArgumentException>(() => impl.MultiplyBT(small, small, new float[3], 2, 2, 2));
      Assert.Throws<ArgumentException>(() => impl.MultiplyAT(small, new float[3], small, 2, 2, 2));
   }

   [Fact]
   public void FactoryReturnsAnImplementationThatWorks()
   {
      var impl = MatMulFactory.Create(threads: 1);
      var c = new float[1];
      impl.Multiply(new float[] { 3 }, new float[] { 4 }, c, 1, 1, 1);
      Assert.Equal(12f, c[0]);
   }

   [Fact]
   public void FactoryFallsBackToManagedWhenNativeIsNotAllowed()
   {
      // The same path is taken when the native library cannot be loaded.
      Assert.IsType<ManagedMatMul>(MatMulFactory.Create(allowNative: false));
      Assert.Contains(MatMulFactory.Available(), i => i is ManagedMatMul);
   }

   private static void Compare(IMatMul impl, Form form, int m, int k, int n, bool accumulate)
   {
      var (a, b, c0) = Inputs(form, m, k, n, seed: m * 7919 + k * 104729 + n);
      var expected = c0.ToArray();
      var actual = c0.ToArray();

      Run(new ReferenceMatMul(), form, a, b, expected, m, k, n, accumulate);
      Run(impl, form, a, b, actual, m, k, n, accumulate);

      AssertClose(expected, actual, k);
   }

   private static void Run(IMatMul impl, Form form, float[] a, float[] b, float[] c, int m, int k, int n, bool accumulate)
   {
      switch (form)
      {
         case Form.AB: impl.Multiply(a, b, c, m, k, n, accumulate); break;
         case Form.ABt: impl.MultiplyBT(a, b, c, m, k, n, accumulate); break;
         default: impl.MultiplyAT(a, b, c, m, k, n, accumulate); break;
      }
   }

   private static (float[] A, float[] B, float[] C) Inputs(Form form, int m, int k, int n, int seed)
   {
      var random = new Random(seed);
      float[] Fill(int count)
      {
         var values = new float[count];
         for (var i = 0; i < count; i++)
            values[i] = (float)(random.NextDouble() * 2 - 1);
         return values;
      }

      // Every form needs m*k values for A and k*n for B; only the meaning of the layout differs.
      _ = form;
      return (Fill(m * k), Fill(k * n), Fill(m * n));
   }

   private static void AssertClose(float[] expected, float[] actual, int k, float scale = 1f)
   {
      Assert.Equal(expected.Length, actual.Length);
      for (var i = 0; i < expected.Length; i++)
      {
         var allowed = Tolerance * scale * Math.Max(1f, MathF.Sqrt(k));
         Assert.True(Math.Abs(expected[i] - actual[i]) <= allowed,
            $"Index {i}: expected {expected[i]}, actual {actual[i]}, allowed difference {allowed}.");
      }
   }
}
