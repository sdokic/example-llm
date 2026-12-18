namespace Llm.Stories.Core.Linear;

/// <summary>Picks the multiply implementation: the native one when its library loads, the managed
/// one otherwise. Training code asks for <see cref="Create"/> and never names an implementation.</summary>
public static class MatMulFactory
{
   /// <summary>The fastest implementation available on this machine. <paramref name="threads"/>
   /// applies to the managed one only; oneMKL manages its own pool. <paramref name="allowNative"/> false
   /// forces the managed one, which is also what happens when the native library is missing.</summary>
   public static IMatMul Create(int? threads = null, bool allowNative = true) =>
      (allowNative ? MklMatMul.TryCreate() : null) ?? (IMatMul)new ManagedMatMul(threads);

   /// <summary>Every implementation that works here, for benchmarks and tests. The managed one is
   /// always present; the native one only when it loads.</summary>
   public static IReadOnlyList<IMatMul> Available(int? threads = null)
   {
      var list = new List<IMatMul> { new ManagedMatMul(threads) };
      var mkl = MklMatMul.TryCreate();
      if (mkl is not null)
         list.Add(mkl);
      return list;
   }
}
