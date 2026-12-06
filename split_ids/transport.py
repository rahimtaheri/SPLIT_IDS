
import numpy as np


class LocalTransport:
    name = 'local'
    def exchange(self, payload):
        return {key: np.asarray(value).copy() for key, value in payload.items()}


class FlowerRecordTransport:
    name = 'flower_records'
    def __init__(self):
        from flwr.common import Array, ArrayRecord, RecordDict
        from flwr.common.serde import recorddict_to_proto, recorddict_from_proto
        self.Array, self.ArrayRecord, self.RecordDict = Array, ArrayRecord, RecordDict
        self.encode, self.decode = recorddict_to_proto, recorddict_from_proto

    def exchange(self, payload):
        arrays = self.ArrayRecord({key: self.Array(np.asarray(value)) for key, value in payload.items()})
        records = self.RecordDict({'split_payload': arrays})
        proto = self.encode(records)
        # Real protobuf byte roundtrip, with no model-weight exchange or raw-feature field.
        copy = type(proto)()
        copy.ParseFromString(proto.SerializeToString())
        recovered = self.decode(copy)['split_payload']
        return {key: value.numpy() for key, value in recovered.items()}


def make_transport(name):
    return FlowerRecordTransport() if name == 'flower_records' else LocalTransport()
