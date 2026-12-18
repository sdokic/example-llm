using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Llm.Stories.Core.Sampling;

namespace Llm.Stories.Core.Model;

/// <summary>The parameters as named tensors in one contiguous <see cref="float"/> array (so the
/// optimizer and the file writer walk it linearly), plus the binary weights file.
/// <para>File: magic <c>STRY</c>, format version (<c>int32</c>), header length (<c>int32</c>), a UTF-8
/// JSON header (config, tokenizer identity, tensor names and shapes in file order), then every tensor
/// as little-endian <c>float32</c>, with nothing after the last value.</para></summary>
public sealed class StoriesWeights
{
   public const string Magic = "STRY";
   public const int FormatVersion = 1;
   private const int MaxHeaderBytes = 1 << 20;

   private static readonly JsonSerializerOptions JsonOptions = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

   public StoriesWeights(StoriesConfig config)
   {
      Spec = new StoriesSpec(config);
      Data = new float[Spec.Total];
   }

   public StoriesConfig Config => Spec.Config;

   public StoriesSpec Spec { get; }

   public float[] Data { get; }

   public Span<float> Get(string name)
   {
      var tensor = Spec.Find(name);
      return Data.AsSpan(tensor.Offset, tensor.Count);
   }

   public Span<float> Get(TensorSpec tensor) => Data.AsSpan(tensor.Offset, tensor.Count);

   /// <summary>Seeded random weights: normal with standard deviation 0.02; the two projections that
   /// write into the residual stream (<c>attn.wo</c> and <c>ffn.w2</c>) are scaled by
   /// <c>1 / sqrt(2 x blocks)</c>; LayerNorm gains are 1, all biases 0. The same seed gives identical
   /// weights.</summary>
   public static StoriesWeights CreateRandom(StoriesConfig config, long seed)
   {
      var weights = new StoriesWeights(config);
      var random = new DeterministicRandom(seed);
      var residualScale = 1.0 / Math.Sqrt(2.0 * config.Blocks);

      foreach (var tensor in weights.Spec.Tensors)
      {
         var values = weights.Get(tensor);
         var name = tensor.Name;

         if (name.EndsWith(".gain", StringComparison.Ordinal))
         {
            values.Fill(1f);
         }
         else if (name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith(".b1", StringComparison.Ordinal) || name.EndsWith(".b2", StringComparison.Ordinal))
         {
            values.Clear();
         }
         else
         {
            var scale = name.EndsWith(".attn.wo", StringComparison.Ordinal) || name.EndsWith(".ffn.w2", StringComparison.Ordinal)
               ? 0.02 * residualScale
               : 0.02;
            for (var i = 0; i < values.Length; i++)
               values[i] = (float)(random.NextGaussian() * scale);
         }
      }

      return weights;
   }

   public StoriesWeights Clone()
   {
      var copy = new StoriesWeights(Config);
      Data.CopyTo(copy.Data, 0);
      return copy;
   }

   /// <summary>What the header of a weights file says, read without loading the values.</summary>
   public sealed record Header(StoriesConfig Config, string TokenizerIdentity);

   private sealed record HeaderJson(StoriesConfig Config, string TokenizerIdentity, List<TensorJson> Tensors);

   private sealed record TensorJson(string Name, int[] Shape);

   public void Save(string path, string tokenizerIdentity)
   {
      ArgumentNullException.ThrowIfNull(tokenizerIdentity);
      if (!BitConverter.IsLittleEndian)
         throw new PlatformNotSupportedException("The weights file is little-endian and this writer copies memory directly.");

      var header = new HeaderJson(Config, tokenizerIdentity,
         [.. Spec.Tensors.Select(t => new TensorJson(t.Name, t.Shape))]);
      var headerBytes = JsonSerializer.SerializeToUtf8Bytes(header, JsonOptions);

      var directory = Path.GetDirectoryName(Path.GetFullPath(path));
      if (!string.IsNullOrEmpty(directory))
         Directory.CreateDirectory(directory);

      using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
      stream.Write(Encoding.ASCII.GetBytes(Magic));
      Span<byte> number = stackalloc byte[4];
      BinaryPrimitives.WriteInt32LittleEndian(number, FormatVersion);
      stream.Write(number);
      BinaryPrimitives.WriteInt32LittleEndian(number, headerBytes.Length);
      stream.Write(number);
      stream.Write(headerBytes);
      stream.Write(MemoryMarshal.AsBytes(Data.AsSpan()));
   }

   /// <summary>Reads only the magic, version and header.</summary>
   /// <exception cref="InvalidDataException">The file is not a valid stories weights file.</exception>
   public static Header ReadHeader(string path)
   {
      using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
      return ReadHeader(stream, path, out _, out _);
   }

   /// <summary>Loads a weights file made for the tokenizer with identity <paramref name="tokenizerIdentity"/>.</summary>
   /// <exception cref="InvalidDataException">The magic, version, config, tensor list or size is wrong,
   /// or the file was made for another tokenizer. The message says which part differs.</exception>
   public static StoriesWeights Load(string path, string tokenizerIdentity)
   {
      ArgumentNullException.ThrowIfNull(tokenizerIdentity);
      if (!BitConverter.IsLittleEndian)
         throw new PlatformNotSupportedException("The weights file is little-endian and this reader copies memory directly.");

      using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
      var header = ReadHeader(stream, path, out var json, out var dataStart);

      if (!string.Equals(header.TokenizerIdentity, tokenizerIdentity, StringComparison.Ordinal))
         throw new InvalidDataException(
            $"{path} was made for tokenizer {header.TokenizerIdentity}, but the tokenizer in use is {tokenizerIdentity}.");

      var weights = new StoriesWeights(header.Config);
      var expected = weights.Spec.Tensors;
      if (json.Tensors.Count != expected.Count)
         throw new InvalidDataException($"{path} lists {json.Tensors.Count} tensors, but this config has {expected.Count}.");

      for (var i = 0; i < expected.Count; i++)
      {
         var listed = json.Tensors[i];
         if (listed.Name != expected[i].Name)
            throw new InvalidDataException($"{path}: tensor {i} is '{listed.Name}', expected '{expected[i].Name}'.");
         if (listed.Shape is null || !listed.Shape.AsSpan().SequenceEqual(expected[i].Shape))
            throw new InvalidDataException(
               $"{path}: tensor '{listed.Name}' has shape [{string.Join(", ", listed.Shape ?? [])}], expected [{string.Join(", ", expected[i].Shape)}].");
      }

      var expectedLength = dataStart + 4L * weights.Spec.Total;
      if (stream.Length != expectedLength)
         throw new InvalidDataException(
            $"{path} is {stream.Length} bytes, expected {expectedLength} ({(stream.Length < expectedLength ? "truncated" : "extra data after the last tensor")}).");

      stream.ReadExactly(MemoryMarshal.AsBytes(weights.Data.AsSpan()));
      return weights;
   }

   private static Header ReadHeader(Stream stream, string path, out HeaderJson json, out long dataStart)
   {
      Span<byte> fixedPart = stackalloc byte[12];
      if (stream.Read(fixedPart) < 12)
         throw new InvalidDataException($"{path} is too short to be a stories weights file.");

      if (!fixedPart[..4].SequenceEqual(Encoding.ASCII.GetBytes(Magic)))
         throw new InvalidDataException($"{path} is not a stories weights file (wrong magic bytes, expected {Magic}).");

      var version = BinaryPrimitives.ReadInt32LittleEndian(fixedPart[4..]);
      if (version != FormatVersion)
         throw new InvalidDataException($"{path} has format version {version}, this program reads version {FormatVersion}.");

      var length = BinaryPrimitives.ReadInt32LittleEndian(fixedPart[8..]);
      if (length < 2 || length > MaxHeaderBytes || length > stream.Length - 12)
         throw new InvalidDataException($"{path} has an invalid header length ({length}).");

      var bytes = new byte[length];
      stream.ReadExactly(bytes);

      try
      {
         json = JsonSerializer.Deserialize<HeaderJson>(bytes, JsonOptions)
            ?? throw new InvalidDataException($"{path}: the header is empty.");
      }
      catch (JsonException e)
      {
         throw new InvalidDataException($"{path}: the header is not valid JSON ({e.Message}).", e);
      }

      if (json.Config is null || json.Tensors is null || json.TokenizerIdentity is null)
         throw new InvalidDataException($"{path}: the header lacks the config, the tokenizer identity or the tensor list.");

      var problems = json.Config.Problems();
      if (problems.Count > 0)
         throw new InvalidDataException($"{path}: the config in the header is invalid. {string.Join(" ", problems)}");

      dataStart = 12 + length;
      return new Header(json.Config, json.TokenizerIdentity);
   }
}
