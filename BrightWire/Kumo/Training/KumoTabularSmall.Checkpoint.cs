using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using BrightData;
using BrightData.LinearAlgebra;

namespace BrightWire.Kumo;

public sealed partial class KumoTabularSmall
{
    static ReadOnlySpan<byte> Magic => "BWKUMOS1"u8;

    /// <summary>Create a full-size, randomly initialized small classifier or regressor.</summary>
    public static KumoTabularSmall Create(LinearAlgebraProvider<float> provider, bool classifier, int seed = 0)
    {
        ArgumentNullException.ThrowIfNull(provider);
        return new(provider, new KumoWeights(new Random(seed)), classifier);
    }

    /// <summary>Create an independent trainer on this model's provider. Starting from a
    /// pretrained checkpoint fine-tunes it. Starting from Create trains from scratch.</summary>
    public KumoTrainer CreateTrainer() => new(this, _lap);

    internal KumoTabularSmall Snapshot(Dictionary<float[], IMatrix<float>> parameters)
        => new(_lap, new KumoWeights((i, _) => parameters.TryGetValue(_storages[i], out var matrix)
            ? matrix.Segment.ToNewArray() : _storages[i]), IsClassifier);

    static KumoTabularSmall? TryLoadNative(LinearAlgebraProvider<float> provider, Stream stream)
    {
        Span<byte> header = stackalloc byte[8];
        if (stream.Length < header.Length)
            throw new InvalidDataException("Truncated Kumo checkpoint");
        stream.ReadExactly(header);
        if (!header.SequenceEqual(Magic)) {
            stream.Position = 0;
            return null;
        }
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("Kumo checkpoint storage requires a little-endian platform");
        bool classifier = stream.ReadByte() switch {
            0 => false, 1 => true, _ => throw new InvalidDataException("Invalid Kumo checkpoint task")
        };
        var model = new KumoTabularSmall(provider, new KumoWeights((_, count) => KumoWeights.ReadFloats(stream, count)), classifier);
        if (stream.Position != stream.Length) throw new InvalidDataException("Unexpected trailing checkpoint data");
        return model;
    }

    /// <summary>Atomically save a portable BrightWire Kumo checkpoint. Load accepts this
    /// format and the original NVIDIA small checkpoints. Plain SGD has no optimizer state.</summary>
    public void Save(string checkpointPath)
    {
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("Kumo checkpoint storage requires a little-endian platform");
        var path = Path.GetFullPath(checkpointPath);
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try {
            using (var file = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                file.Write(Magic);
                file.WriteByte(IsClassifier ? (byte)1 : (byte)0);
                foreach (var data in _storages)
                    file.Write(MemoryMarshal.AsBytes(data.AsSpan()));
                file.Flush(true);
            }
            File.Move(temporary, path, true);
        }
        finally {
            File.Delete(temporary);
        }
    }
}
