"""Read video and matching action and state labels from WebDataset tar shards."""

import io
import json
import tarfile
from collections import deque
from contextlib import ExitStack
from copy import copy
from functools import partial
from operator import index as integer_index
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dataset.labels.actions_states import BUTTONS
from dataset.labels.masks import mask_palette, split_mask_labels
from dataset.postprocessing.packing import MASK_FILES
from dataset.utils import get_match_path

COMPANION_FORMATS = {"masks": "gray", "depth": "gray16le"}
LABEL_TABLES = ("events", "actions", "states", "cameras", "poses")
BASE_MODALITIES = ("rgb", "actions", "states")
SAMPLE_MODALITIES = (*BASE_MODALITIES, "audio", "masks", "depth", "visibility")



class CounterStrikeDataset:
    """Read fixed-length video, action and state sequences from WebDataset shards."""

    def __init__(self, dataset, sequence_length=1, stride=1, keys=None, split=None, modalities=()):
        """Locate each clip in the tar files and count its available video windows."""
        self.dataset = Path(dataset).resolve()
        self._download = None
        self._set_options(sequence_length, stride, modalities)

        membership = None
        if self.dataset.is_dir() and self.dataset.parent.name == "releases":
            from dataset.splits import read_release_matches

            membership = read_release_matches(self.dataset, split)
            self.dataset = self.dataset.parent.parent
            matches = pd.read_parquet(self.dataset / "metadata/matches.parquet", columns=["match_id"])
            if not membership.match_id.isin(matches.match_id).all():
                raise ValueError("Release matches are missing from central metadata")

        index_path = self.dataset / "indexes/shards.parquet"
        if index_path.exists():
            index = pd.read_parquet(index_path)
            if membership is not None:
                index = index[index.match_id.isin(membership.match_id)]
                if not membership.match_id.isin(index.match_id).all():
                    raise ValueError("Release matches are missing from the shard index")
            elif split is not None:
                if split not in ("train", "val", "test"):
                    raise ValueError("split must be train, val or test")
                matches = pd.read_parquet(self.dataset / "splits" / f"{split}.parquet", columns=["match_id"])
                index = index[index.match_id.isin(matches.match_id)]
            shards = [self.dataset / name for name in index.file]
        else:
            if membership is not None or split is not None:
                raise ValueError("Split selection requires the central shard index")
            shards = [self.dataset] if self.dataset.is_file() and self.dataset.suffix == ".tar" else sorted(path for path in self.dataset.glob("*.tar") if not path.name.endswith((".depth.tar", ".masks.tar")))
            if not shards:
                raise ValueError("Expected a release dataset or .tar shards; raw datasets are not supported")

        self.clips = self._read_shards(shards)
        if membership is not None and not self.clips.empty:
            self.clips = self.clips[self.clips.match_id.isin(membership.match_id)]
        if self._companions and not self.clips.empty:
            self._read_companions(self.clips, self._companions)
        self._set_windows(keys)

    @classmethod
    def from_hub(cls, repo_id, *, release, split=None, map_name=None, sequence_length=1, stride=1, modalities=()):
        """Open a finalized Hub release and download its shards when first read.

        Args:
            repo_id: Hugging Face dataset ID, such as "ArnieRamesh/CounterStrike-Dataset".
            release: Published folder name under releases/, such as "0.1k" or "1k".
            split: "train", "val", "test", or None for the whole release.
            map_name: Map name, such as "de_dust2", or None for all maps.
            sequence_length: Number of consecutive frames in each window. Defaults to 1.
            stride: Number of frames between window starts. Defaults to 1.
            modalities: Optional "audio", "masks", or "depth" data where available.
                RGB, actions, and states are included in each window.
        """
        from huggingface_hub import HfApi, hf_hub_download

        if not release or Path(release).name != release or release in {".", ".."}:
            raise ValueError("Expected a release name such as '1k'")
        if split not in (None, "train", "val", "test"):
            raise ValueError("split must be train, val or test")

        reader = cls.__new__(cls)
        reader._set_options(sequence_length, stride, modalities)
        revision = HfApi().dataset_info(repo_id).sha
        download = partial(hf_hub_download, repo_id, repo_type="dataset", revision=revision)
        release_path = f"releases/{release}"
        matches = pd.read_parquet(download(f"{release_path}/matches.parquet"), columns=["match_id", "split"])
        if split is not None:
            matches = matches[matches.split.eq(split)]

        # Tiny includes selected shards and rounds from each match.
        shards_path = f"{release_path}/shards.parquet" if release == "tiny" else "indexes/shards.parquet"
        clips_path = f"{release_path}/clips.parquet" if release == "tiny" else "metadata/clips.parquet"
        shards = pd.read_parquet(download(shards_path))
        shards = shards[shards.match_id.isin(matches.match_id)].sort_values("file")
        clips = pd.read_parquet(download(clips_path)).rename(columns={"num_frames": "frames"})
        clips = clips[clips.match_id.isin(matches.match_id)].sort_values(["match_id", "round_idx", "pov_idx"])
        if not (matches.match_id.isin(shards.match_id).all() and matches.match_id.isin(clips.match_id).all()):
            raise ValueError("Release matches are missing from the clip or shard index")

        if map_name is not None:
            clips = clips[clips["map"].eq(map_name)]
            shards = shards[shards.match_id.isin(clips.match_id)]

        reader.dataset = repo_id
        reader.clips = clips
        reader._set_windows(None)
        for name in reader._companions:
            if shards[f"{name}_file"].isna().any():
                raise ValueError(f"Release clips are missing the requested {name} modality")
        reader._download = download
        reader._hub_revision = revision
        reader._shards_by_match = {match: group.to_dict("records") for match, group in shards.groupby("match_id", sort=False)}
        reader._cached_match = None
        reader._cached_clips = {}
        reader._remaining_shards = deque()
        return reader

    @staticmethod
    def _read_shards(shards):
        """Read clip metadata and the byte position of each file in its tar."""
        rows = []
        suffixes = ("rgb.mp4", "audio.flac", "actions.npy", "states.npy", "metadata.json")
        for shard in shards:
            members = {}
            metadata = {}
            with tarfile.open(shard, "r:") as archive:
                for member in archive:
                    if not member.isfile():
                        continue

                    suffix = next((s for s in suffixes if member.name.endswith("." + s)), None)
                    if suffix is None:
                        continue

                    key = member.name[: -(len(suffix) + 1)]
                    if not key or Path(key).name != key:
                        raise ValueError("Unsafe sample key in shard")

                    entries = members.setdefault(key, {})
                    if suffix in entries:
                        raise ValueError(f"Duplicate shard member: {member.name}")
                    entries[suffix] = (member.offset_data, member.size)

                    if suffix == "metadata.json":
                        metadata[key] = json.load(archive.extractfile(member))

            for key, entries in members.items():
                if set(entries) != set(suffixes):
                    raise ValueError(f"Incomplete shard sample: {key}")

                row = dict(metadata[key])
                if row.get("sample_key") != key:
                    raise ValueError("Shard sample key differs from its metadata")

                for field in ("frames", "frame0_tick", "fps", "frame_tick_stride"):
                    if type(row.get(field)) is not int:
                        raise ValueError(f"Invalid {field} in shard metadata: {key}")

                if row["frames"] < 1 or row["frame0_tick"] < 0:
                    raise ValueError(f"Invalid clip interval: {key}")

                rows.append(dict(row, shard=str(shard), members=entries))

        return pd.DataFrame(rows, columns=None if rows else ["sample_key", "frames", "fps", "frame_tick_stride"])

    def _set_options(self, sequence_length, stride, modalities):
        """Validate window and modality settings."""
        if sequence_length < 1 or stride < 1:
            raise ValueError("sequence_length and stride must be positive")
        if set(modalities) - {"audio", *COMPANION_FORMATS} or len(set(modalities)) != len(modalities):
            raise ValueError("Optional modalities are audio, depth and masks")
        self.sequence_length, self.stride = sequence_length, stride
        self.modalities = tuple(modalities)
        self._companions = tuple(name for name in modalities if name in COMPANION_FORMATS)

    def _set_windows(self, keys):
        """Select clips and count the available windows."""
        if keys is not None:
            keys = set(keys)
            if keys - set(self.clips.sample_key):
                raise ValueError("Unknown clip key")
            self.clips = self.clips[self.clips.sample_key.isin(keys)]

        self.clips = self.clips.reset_index(drop=True)
        if self.clips.empty:
            self.window_ends = np.array([], dtype=np.int64)
            return

        if not self.clips.sample_key.is_unique:
            raise ValueError("Duplicate clip keys")

        if not ((self.clips.fps > 0) & (self.clips.frame_tick_stride >= 1) & (self.clips.fps * self.clips.frame_tick_stride == 64)).all():
            raise ValueError("Video frame rate and demo tick interval disagree")

        # Map a dataset index to one clip and one sliding window within that clip.
        counts = np.maximum(0, (self.clips.frames.to_numpy(dtype=np.int64) - self.sequence_length) // self.stride + 1)
        self.window_ends = np.cumsum(counts)

    @staticmethod
    def _read_companions(clips, modalities, companion_paths=None):
        """Attach requested depth and mask files from the matching companion archives."""
        clips["companion_files"] = [{} for _ in range(len(clips))]
        clips["modalities"] = [list(modalities) for _ in range(len(clips))]
        for name in modalities:
            clips[name] = [None for _ in range(len(clips))]
        for shard, rows in clips.groupby("shard", sort=False):
            for name in modalities:
                companion = companion_paths[name] if companion_paths is not None else Path(shard).with_suffix(f".{name}.tar")
                suffixes = ("depth.mkv",) if name == "depth" else MASK_FILES
                expected = {f"{key}.{suffix}" for key in rows.sample_key for suffix in suffixes} | {"metadata.json"}
                with tarfile.open(companion, "r:") as archive:
                    members = {}
                    for member in archive:
                        if not member.isfile():
                            continue
                        if member.name in members:
                            raise ValueError(f"Duplicate companion member: {member.name}")
                        members[member.name] = member
                    if set(members) != expected:
                        raise ValueError(f"Companion samples do not match base shard: {companion}")
                    metadata = json.load(archive.extractfile(members["metadata.json"]))
                    shared, overrides = metadata["shared"], metadata["samples"]
                    if set(overrides) - set(rows.sample_key):
                        raise ValueError("Companion metadata refers to an unknown sample")
                    for index, row in rows.iterrows():
                        clips.at[index, name] = {**shared, **overrides.get(row.sample_key, {})}
                        for suffix in suffixes:
                            member = members[f"{row.sample_key}.{suffix}"]
                            row.members[suffix] = (member.offset_data, member.size)
                            clips.at[index, "companion_files"][suffix] = str(companion)

    def _clip_files(self, row):
        """Find a clip in the cached shards, downloading its archives as needed."""
        if self._download is None:
            return row
        if self._cached_match != row.match_id:
            self._cached_match = row.match_id
            self._cached_clips = {}
            self._remaining_shards = deque(self._shards_by_match[row.match_id])
        while row.sample_key not in self._cached_clips and self._remaining_shards:
            shard = self._remaining_shards[0]
            if any(pd.isna(shard[f"{name}_file"]) for name in self._companions):
                raise ValueError(f"Requested companion data is missing for {row.sample_key}")
            clips = self._read_shards([self._download(shard["file"])])
            if self._companions:
                companions = {name: self._download(shard[f"{name}_file"]) for name in self._companions}
                self._read_companions(clips, self._companions, companions)
            self._cached_clips.update((clip["sample_key"], SimpleNamespace(**clip)) for clip in clips.to_dict("records"))
            self._remaining_shards.popleft()
        if row.sample_key not in self._cached_clips:
            raise ValueError(f"Clip is missing from the shards: {row.sample_key}")
        clip = self._cached_clips[row.sample_key]
        if (clip.frames, clip.frame0_tick, clip.fps, clip.frame_tick_stride) != (row.frames, row.frame0_tick, row.fps, row.frame_tick_stride):
            raise ValueError(f"Shard timing differs from the clip index: {row.sample_key}")
        return clip

    def __len__(self):
        """Return the number of available windows."""
        return int(self.window_ends[-1]) if len(self.window_ends) else 0

    def prefetch(self, map_name=None):
        """Cache all shards in the selected Hub split, optionally for one map."""
        if self._download is None:
            raise ValueError("Prefetch is for Hub datasets")
        clips = self.clips if map_name is None else self.clips[self.clips["map"].eq(map_name)]
        for match in clips.match_id.unique():
            for shard in self._shards_by_match[match]:
                self._download(shard["file"])
                for name in self._companions:
                    self._download(shard[f"{name}_file"])

    @staticmethod
    def _read_file(row, filename):
        """Read a clip file using its byte position inside the tar archive."""
        offset, size = row.members[filename]
        path = getattr(row, "companion_files", {}).get(filename, row.shard)
        with open(path, "rb") as source:
            source.seek(offset)
            body = source.read(size)

        if len(body) != size:
            raise ValueError(f"Incomplete file in shard: {row.sample_key}.{filename}")
        return body

    def _clip_row(self, key):
        """Find a clip by its sample key."""
        rows = self.clips[self.clips.sample_key == key]
        if len(rows) != 1:
            raise ValueError(f"Unknown clip key: {key}")
        return rows.iloc[0]

    def read_file(self, key, filename):
        """Read a named file for a clip without extracting it to disk."""
        return self._read_file(self._clip_files(self._clip_row(key)), filename)

    def label_path(self, match_id, name):
        """Get a local Parquet path, caching the full table if it comes from the Hub."""
        if name not in LABEL_TABLES:
            raise ValueError("Label must be events, actions, states, cameras or poses")
        return self._local_file(f"{self._label_directory(match_id)}/{name}.parquet")

    def label_paths(self, match_id, names):
        """Return paths to the selected tables so a query engine can read them directly."""
        names = tuple(names)
        if set(names) - set(LABEL_TABLES):
            raise ValueError("Labels must be selected from events, actions, states, cameras and poses")
        directory = self._label_directory(match_id)
        root = str(self.dataset) if self._download is None else f"hf://datasets/{self.dataset}@{self._hub_revision}"
        return {name: f"{root}/{directory}/{name}.parquet" for name in names}

    def _label_directory(self, match_id):
        """Find the label folder for a match in the current selection."""
        rows = self.clips[self.clips.match_id.eq(match_id)]
        if rows.empty:
            raise ValueError(f"Match is outside the release selection: {match_id}")
        return f"labels/{get_match_path(rows.iloc[0]['map'], match_id).as_posix()}"

    def _local_file(self, filename):
        """Find a file locally or cache it from the pinned Hub revision."""
        return Path(self._download(filename)) if self._download is not None else self.dataset / filename

    def read_annotations(self, sample_key, name, start_frame=0, num_frames=None):
        """Read the boxes, poses or cameras recorded in a clip's frame interval."""
        if name not in ("boxes", "poses", "cameras"):
            raise ValueError("Annotation must be boxes, poses or cameras")
        row = self._clip_row(sample_key)
        stop = row.frames if num_frames is None else start_frame + num_frames
        if not 0 <= start_frame < stop <= row.frames:
            raise ValueError(f"Annotation window is outside clip {sample_key}")
        directory = get_match_path(row["map"], row.match_id).as_posix()
        filters = [("frame_idx", ">=", start_frame), ("frame_idx", "<", stop)]
        if name == "boxes":
            path = self._local_file(f"annotations/{directory}/visibility.parquet")
            filters.extend([("round_idx", "=", int(row.round_idx)), ("pov_idx", "=", int(row.pov_idx))])
        else:
            path = self._local_file(f"labels/{directory}/{name}.parquet")
            filters.append(("sample_key", "=", sample_key))
        return pq.read_table(path, filters=filters, partitioning=None)

    def iter_masks(self, key, separated=False):
        """Decode mask label frames, optionally recovering the three separate masks."""
        row = self._clip_files(self._clip_row(key))
        if "masks.mkv" not in row.members:
            raise ValueError("Load this dataset with modalities=('masks',) to read masks")
        with av.open(io.BytesIO(self._read_file(row, "masks.mkv"))) as video:
            if video.streams.video[0].average_rate != row.fps:
                raise ValueError("Mask frame rate differs from base metadata")
            count = 0
            for frame in video.decode(video=0):
                if count >= row.frames:
                    raise ValueError("Mask video has more frames than base metadata")
                labels = frame.to_ndarray(format="gray")
                yield split_mask_labels(labels, row.masks) if separated else labels
                count += 1
            if count != row.frames:
                raise ValueError("Mask frame count differs from base metadata")

    def read_actions(self, row):
        """Load the full actions array for a row in dataset.clips."""
        actions = np.load(io.BytesIO(self._read_file(self._clip_files(row), "actions.npy")), allow_pickle=False)
        ticks = row.frame0_tick + np.arange(row.frames) * row.frame_tick_stride
        if len(actions) != row.frames or not np.array_equal(actions["tick"], ticks):
            raise ValueError(f"Misaligned labels: {row.sample_key}")
        return actions

    def read_states(self, row):
        """Load the full states array for a row in dataset.clips."""
        states = np.load(io.BytesIO(self._read_file(self._clip_files(row), "states.npy")), allow_pickle=False)
        ticks = row.frame0_tick + np.arange(row.frames) * row.frame_tick_stride
        if len(states) != row.frames or not np.array_equal(states["tick"], ticks):
            raise ValueError(f"Misaligned labels: {row.sample_key}")
        return states

    def _read_audio(self, row):
        """Decode a clip's stereo samples into channel-first float arrays."""
        with av.open(io.BytesIO(self._read_file(self._clip_files(row), "audio.flac"))) as audio:
            channels = int(row.audio_channels)
            chunks = []
            for frame in audio.decode(audio=0):
                values = frame.to_ndarray()
                if not frame.format.is_planar:
                    values = values.reshape(-1, channels).T
                scale = float(-np.iinfo(values.dtype).min) if values.dtype.kind == "i" else 1.0
                chunks.append(values.astype(np.float32) / scale)
        values = np.concatenate(chunks, axis=1)
        if values.shape != (channels, row.num_audio_samples):
            raise ValueError(f"Audio sample count differs from metadata: {row.sample_key}")
        return values

    def _format_sample(self, row, start, length, images, actions, states, video_layers, audio):
        """Return the requested arrays and the frame coordinates they share."""
        end = start + length
        indices = np.arange(start, end, dtype=np.int64)
        sample = {
            "sample_key": row.sample_key,
            "frame_indices": indices,
            "ticks": row.frame0_tick + indices * row.frame_tick_stride,
            "fps": int(row.fps),
        }
        for name in ("map", "match_id", "round_idx", "pov_idx", "team_side"):
            value = row.get(name) if isinstance(row, pd.Series) else getattr(row, name, None)
            if value is not None:
                sample[name] = value.item() if isinstance(value, np.generic) else value
        if images is not None:
            sample["rgb"] = np.stack(images).transpose(0, 3, 1, 2).copy()
        if actions is not None:
            action = {name: np.array(actions[name][start:end]) for name in actions.dtype.names}
            action["tick"] = sample["ticks"].copy()
            # Expand the stored button bits into one boolean column per action.
            action["buttons"] = (action["buttons"][:, None] & (1 << np.arange(len(BUTTONS)))) != 0
            sample["actions"] = action
        if states is not None:
            state = {name: np.array(states[name][start:end]) for name in states.dtype.names}
            state["tick"] = sample["ticks"].copy()
            sample["states"] = state

        sample.update({name: np.stack(frames) for name, frames in video_layers.items()})
        if "masks" in sample:
            sample["mask_palette"] = mask_palette(self._clip_files(row).masks, row.pov_idx)
        if audio is not None:
            rate = int(row.audio_sample_rate)
            sample["audio"] = audio[:, round(start * rate / row.fps):round(end * rate / row.fps)].copy()
            sample["audio_sample_rate"] = rate
        return sample

    def _open_video(self, row, filename="rgb.mp4"):
        """Open a clip's video and check its frame rate."""
        video = av.open(io.BytesIO(self._read_file(self._clip_files(row), filename)))
        stream = video.streams.video[0]
        # Window lengths come from verified counts, not the MP4 header.
        if stream.average_rate != row.fps:
            video.close()
            raise ValueError(f"Video frame rate differs from shard metadata: {row.sample_key}")

        return video

    def __getitem__(self, index):
        """Read one video window and its matching labels."""
        if index < 0:
            index += len(self)

        if not 0 <= index < len(self):
            raise IndexError(index)

        clip_index = int(np.searchsorted(self.window_ends, index, side="right"))
        first_window = int(self.window_ends[clip_index - 1]) if clip_index else 0
        start = (index - first_window) * self.stride
        return self._read_window(self.clips.iloc[clip_index], start, self.sequence_length)

    def read_window(self, sample_key, start_frame=0, num_frames=None):
        """Read a clip window from a zero-based frame, defaulting to sequence_length frames."""
        row = self._clip_row(sample_key)
        start_frame = integer_index(start_frame)
        num_frames = self.sequence_length if num_frames is None else integer_index(num_frames)
        if start_frame < 0 or num_frames < 1 or start_frame + num_frames > row.frames:
            raise ValueError(f"Window is outside clip {sample_key} ({row.frames} frames)")
        return self._read_window(row, start_frame, num_frames)

    def load_samples(self, clips, *, modalities=None):
        """Yield aligned model windows from clip rows with a sample key.

        Rows may provide start_frame and num_frames, which default to zero and
        sequence_length. Pass modalities to select the exact arrays to return.
        """
        names = (*BASE_MODALITIES, *self.modalities) if modalities is None else tuple(modalities)
        if not names or set(names) - set(SAMPLE_MODALITIES) or len(set(names)) != len(names):
            raise ValueError(f"Select unique sample modalities from {', '.join(SAMPLE_MODALITIES)}")

        reader = copy(self)
        reader._companions = tuple(name for name in names if name in COMPANION_FORMATS)
        reader._cached_match = None
        local_shard, local_clips = None, {}
        if isinstance(clips, pd.DataFrame):
            clips = clips.to_dict("records")
        elif hasattr(clips, "iter_rows"):
            clips = clips.iter_rows(named=True)
        for selection in clips:
            row = self._clip_row(selection["sample_key"])
            start = integer_index(selection.get("start_frame", 0))
            length = integer_index(selection.get("num_frames", self.sequence_length))
            if start < 0 or length < 1 or start + length > row.frames:
                raise ValueError(f"Window is outside clip {row.sample_key} ({row.frames} frames)")
            if reader._companions and reader._download is None:
                if row.shard != local_shard:
                    local_shard = row.shard
                    rows = reader._read_shards([local_shard])
                    reader._read_companions(rows, reader._companions)
                    local_clips = {item.sample_key: item for item in rows.itertuples(index=False)}
                row = local_clips[row.sample_key]
            yield reader._read_window(row, start, length, names)

    def _visibility_window(self, row, start, length):
        """Convert frame boxes and visibility flags to fixed arrays indexed by player ID."""
        table = self.read_annotations(row.sample_key, "boxes", start, length)
        shape = (length, 10)
        result = {name: np.zeros(shape, dtype=bool) for name in ("box_valid", "visible", "line_of_sight", "smoke_possible")}
        result["boxes"] = np.zeros((*shape, 4), dtype=np.int32)
        result["annotated"] = np.zeros(length, dtype=bool)
        result["camera_known"] = np.zeros(length, dtype=bool)
        for frame in table.to_pylist():
            at = frame["frame_idx"] - start
            result["annotated"][at] = True
            result["camera_known"][at] = bool(frame["camera_known"])
            for player in frame["players"]:
                slot = player["player_id"]
                if not 0 <= slot < shape[1]:
                    raise ValueError(f"Visibility player ID is outside the match slots: {slot}")
                for name in ("visible", "line_of_sight", "smoke_possible"):
                    result[name][at, slot] = bool(player[name])
                if player["bbox"] is not None:
                    result["boxes"][at, slot] = player["bbox"]
                    result["box_valid"][at, slot] = True
        return result

    def read_round(self, match_id, round_idx, start_tick=None, num_frames=None, *, modalities=None):
        """Read one shared demo-tick window in CT then T order, padding missing frames."""
        rows = self.clips[self.clips.match_id.eq(match_id) & self.clips.round_idx.eq(round_idx)]
        if len(rows) != 10 or not rows.pov_idx.is_unique:
            raise ValueError(f"Expected ten released POVs for {match_id}, round {round_idx}")
        rows = rows.sort_values(["team_side", "pov_idx"])
        fps = int(rows.fps.iloc[0])
        stride = int(rows.frame_tick_stride.iloc[0])
        start_tick = int(rows.frame0_tick.min()) if start_tick is None else integer_index(start_tick)
        num_frames = self.sequence_length if num_frames is None else integer_index(num_frames)
        offsets = rows.frame0_tick.to_numpy(dtype=np.int64) - start_tick
        if num_frames < 1 or rows.fps.nunique() != 1 or np.any(offsets % stride):
            raise ValueError("Round window must use a positive frame count and the shared capture tick grid")

        valid = np.zeros((len(rows), num_frames), dtype=bool)
        result = dict(ticks=start_tick + np.arange(num_frames) * stride, fps=fps,
                      pov_ids=rows.pov_idx.to_numpy(dtype=np.int64, copy=True), player_ids=rows.player_id.to_numpy(dtype=np.int64, copy=True),
                      team_sides=tuple(rows.team_side), sample_keys=tuple(rows.sample_key), valid_frames=valid,
                      match_id=str(match_id), round_idx=int(round_idx))
        if "map" in rows:
            result["map"] = str(rows["map"].iloc[0])
        windows = []
        for slot, (offset, row) in enumerate(zip(offsets // stride, rows.itertuples(index=False))):
            first = max(0, offset)
            stop = min(num_frames, offset + row.frames)
            if first < stop:
                windows.append((slot, first, stop, row, first - offset))
        if not windows:
            raise ValueError("The round has no captured frames in the requested window")

        if modalities is None:
            samples = (self._read_window(row, start, stop - first) for _, first, stop, row, start in windows)
        else:
            clips = (dict(sample_key=row.sample_key, start_frame=start, num_frames=stop - first)
                     for _, first, stop, row, start in windows)
            samples = self.load_samples(clips, modalities=modalities)

        for (slot, first, stop, _, _), sample in zip(windows, samples, strict=True):
            valid[slot, first:stop] = True
            for name in ("rgb", *COMPANION_FORMATS, "frame_indices"):
                if name not in sample:
                    continue
                values = sample[name]
                if name not in result:
                    shape = (len(rows), num_frames, *values.shape[1:])
                    result[name] = np.full(shape, -1 if name == "frame_indices" else 0, dtype=values.dtype)
                result[name][slot, first:stop] = values
            for name in ("actions", "states", "visibility"):
                if name not in sample:
                    continue
                target = result.setdefault(name, {})
                for field, values in sample[name].items():
                    if field not in target:
                        target[field] = np.zeros((len(rows), num_frames, *values.shape[1:]), dtype=values.dtype)
                    target[field][slot, first:stop] = values
            if "mask_palette" in sample:
                if "mask_palette" not in result:
                    result["mask_palette"] = np.zeros((len(rows), *sample["mask_palette"].shape), dtype=np.uint8)
                result["mask_palette"][slot] = sample["mask_palette"]
            if "audio" in sample:
                rate = sample["audio_sample_rate"]
                if "audio" not in result:
                    result["audio_sample_rate"] = rate
                    result["audio"] = np.zeros((len(rows), sample["audio"].shape[0], round(num_frames * rate / fps)), dtype=np.float32)
                if rate != result["audio_sample_rate"] or sample["audio"].shape[0] != result["audio"].shape[1]:
                    raise ValueError("POVs have different audio formats")
                left, right = round(first * rate / fps), round(stop * rate / fps)
                count = min(right - left, sample["audio"].shape[1])
                result["audio"][slot, :, left:left + count] = sample["audio"][:, :count]
        return result

    def _read_window(self, row, start, num_frames, modalities=None):
        """Decode the requested frames and their matching labels."""
        names = (*BASE_MODALITIES, *self.modalities) if modalities is None else modalities
        actions = self.read_actions(row) if "actions" in names else None
        states = self.read_states(row) if "states" in names else None
        frames = self._video_window(row, start, num_frames, "rgb.mp4", "rgb24") if "rgb" in names else None
        layers = {name: self._video_window(row, start, num_frames, f"{name}.mkv", COMPANION_FORMATS[name]) for name in self._companions}
        audio = self._read_audio(row) if "audio" in names else None
        sample = self._format_sample(row, start, num_frames, frames, actions, states, layers, audio)
        if "visibility" in names:
            sample["visibility"] = self._visibility_window(row, start, num_frames)
        return sample

    def _video_window(self, row, start, num_frames, filename, pixel_format):
        """Seek to a frame interval and verify every decoded timestamp."""
        with self._open_video(row, filename) as video:
            stream = video.streams.video[0]
            origin = stream.start_time or 0

            # Seek near the requested window, then decode forward to its first frame.
            video.seek(origin + int(start / (row.fps * stream.time_base)), stream=stream)

            images = []
            for decoded in video.decode(video=0):
                at = round((decoded.pts - origin) * stream.time_base * row.fps)
                if at < start:
                    continue

                if at != start + len(images):
                    raise ValueError("Video frame timestamps do not match the recorded frame rate")

                images.append(decoded.to_ndarray(format=pixel_format))
                if len(images) == num_frames:
                    return images

        raise ValueError("Video ended before the requested window")

    def __iter__(self):
        """Read the video once per clip and yield each complete window."""
        for row in self.clips.itertuples():
            if row.frames >= self.sequence_length:
                yield from self._iter_clip(row, self.sequence_length, self.stride)

    def iter_clip(self, sample_key, chunk_frames=16):
        """Decode a full POV once and yield nonoverlapping chunks, including the final short chunk."""
        chunk_frames = integer_index(chunk_frames)
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be positive")
        yield from self._iter_clip(self._clip_row(sample_key), chunk_frames, chunk_frames, include_tail=True)

    def _iter_clip(self, row, length, stride, include_tail=False):
        """Decode video layers together and keep only the frames needed for each window."""
        actions = self.read_actions(row)
        states = self.read_states(row)
        audio = self._read_audio(row) if "audio" in self.modalities else None
        with ExitStack() as stack:
            video = stack.enter_context(self._open_video(row))
            stream = video.streams.video[0]
            layers = {name: stack.enter_context(self._open_video(row, f"{name}.mkv")) for name in self._companions}
            layer_frames = {name: iter(layer.decode(video=0)) for name, layer in layers.items()}
            layer_windows = {name: deque(maxlen=length) for name in layers}
            images = deque(maxlen=length)
            count = 0
            for index, decoded in enumerate(video.decode(video=0)):
                at = round((decoded.pts - (stream.start_time or 0)) * stream.time_base * row.fps)
                if at != index or index >= row.frames:
                    raise ValueError("Video timestamps/frame count differ from shard metadata")

                images.append(decoded.to_ndarray(format="rgb24"))
                for name, frames in layer_frames.items():
                    frame = next(frames, None)
                    source = layers[name].streams.video[0]
                    if frame is None or round((frame.pts - (source.start_time or 0)) * source.time_base * row.fps) != index:
                        raise ValueError(f"{name} timestamps differ from RGB: {row.sample_key}")
                    layer_windows[name].append(frame.to_ndarray(format=COMPANION_FORMATS[name]))
                start = index + 1 - length
                if start >= 0 and start % stride == 0:
                    yield self._format_sample(row, start, length, images, actions, states, layer_windows, audio)
                    if include_tail:
                        images.clear()
                        for window in layer_windows.values():
                            window.clear()
                count += 1

            if count != row.frames:
                raise ValueError("Video ended before all label records were read")
            if any(next(frames, None) is not None for frames in layer_frames.values()):
                raise ValueError(f"Companion video has more frames than RGB: {row.sample_key}")
            if include_tail and images:
                yield self._format_sample(row, count - len(images), len(images), images, actions, states, layer_windows, audio)
