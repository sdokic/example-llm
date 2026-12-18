using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Training;

namespace Llm.Stories.Trainer.Training;

public sealed record CheckpointData(CheckpointHeader Header, float[] Weights, float[] FirstMoment, float[] SecondMoment);

/// <summary>One file with everything needed to continue a run: magic <c>SCKP</c>, format version
/// (<c>int32</c>), header length (<c>int32</c>), a JSON header (step, seed, all training options,
/// config, tokenizer identity, last losses), then the weights, Adam's first moments and second moments
/// as little-endian <c>float32</c>. Written to a temporary file in the same folder and then moved over the
/// old one, so a crash never leaves half a file.</summary>
public static class Checkpoint
{
   public const string Magic = CheckpointFormat.Magic;
   public const int FormatVersion = CheckpointFormat.FormatVersion;

   public static string TempPath(string path) => path + ".tmp";

   public static void Write(string path, CheckpointHeader header, StoriesWeights weights, StoriesAdam adam)
   {
      ArgumentNullException.ThrowIfNull(header);
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(adam);
      if (!BitConverter.IsLittleEndian)
         throw new PlatformNotSupportedException("Checkpoints are little-endian and this writer copies memory directly.");

      var directory = Path.GetDirectoryName(Path.GetFullPath(path));
      if (!string.IsNullOrEmpty(directory))
         Directory.CreateDirectory(directory);

      var temp = TempPath(path);
      var headerBytes = CheckpointFormat.SerializeHeader(header);
      using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
      {
         stream.Write(Encoding.ASCII.GetBytes(Magic));
         Span<byte> number = stackalloc byte[4];
         BinaryPrimitives.WriteInt32LittleEndian(number, FormatVersion);
         stream.Write(number);
         BinaryPrimitives.WriteInt32LittleEndian(number, headerBytes.Length);
         stream.Write(number);
         stream.Write(headerBytes);
         stream.Write(MemoryMarshal.AsBytes(weights.Data.AsSpan()));
         stream.Write(MemoryMarshal.AsBytes(adam.FirstMoment.AsSpan()));
         stream.Write(MemoryMarshal.AsBytes(adam.SecondMoment.AsSpan()));
         stream.Flush(flushToDisk: true);
      }

      File.Move(temp, path, overwrite: true);
   }

   /// <exception cref="InvalidDataException">The file is not a valid checkpoint (magic, version,
   /// header, or size).</exception>
   public static CheckpointData Read(string path)
   {
      if (!BitConverter.IsLittleEndian)
         throw new PlatformNotSupportedException("Checkpoints are little-endian and this reader copies memory directly.");

      using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
      var header = CheckpointFormat.ReadHeader(stream, path, out var length);

      var count = new StoriesSpec(header.Config).Total;
      var expected = (long)CheckpointFormat.FixedBytes + length + (3L * 4 * count);
      if (stream.Length != expected)
         throw new InvalidDataException(
            $"{path} is {stream.Length} bytes, expected {expected} ({(stream.Length < expected ? "truncated" : "extra data at the end")}).");

      var weights = new float[count];
      var first = new float[count];
      var second = new float[count];
      stream.ReadExactly(MemoryMarshal.AsBytes(weights.AsSpan()));
      stream.ReadExactly(MemoryMarshal.AsBytes(first.AsSpan()));
      stream.ReadExactly(MemoryMarshal.AsBytes(second.AsSpan()));
      return new CheckpointData(header, weights, first, second);
   }
}
