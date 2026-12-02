"""Unpack a RAR (or any archive libarchive reads) with the system libarchive, refusing paths that escape and links."""
import ctypes, sys, pathlib
src, dst = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
L = ctypes.CDLL('libarchive.so.13')
L.archive_read_new.restype = ctypes.c_void_p
L.archive_entry_pathname_utf8.restype = ctypes.c_char_p; L.archive_entry_pathname_utf8.argtypes = [ctypes.c_void_p]
L.archive_entry_pathname.restype = ctypes.c_char_p; L.archive_entry_pathname.argtypes = [ctypes.c_void_p]
L.archive_entry_filetype.restype = ctypes.c_uint; L.archive_entry_filetype.argtypes = [ctypes.c_void_p]
L.archive_entry_size.restype = ctypes.c_longlong; L.archive_entry_size.argtypes = [ctypes.c_void_p]
L.archive_read_data.restype = ctypes.c_ssize_t; L.archive_read_data.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
for f in ('archive_read_support_format_all', 'archive_read_support_filter_all', 'archive_read_next_header', 'archive_read_open_filename', 'archive_read_free', 'archive_read_data_skip'):
    getattr(L, f).argtypes = [ctypes.c_void_p] + ([ctypes.POINTER(ctypes.c_void_p)] if f == 'archive_read_next_header' else [ctypes.c_char_p, ctypes.c_size_t] if f == 'archive_read_open_filename' else [])
L.archive_error_string.restype = ctypes.c_char_p; L.archive_error_string.argtypes = [ctypes.c_void_p]
a = L.archive_read_new(); L.archive_read_support_format_all(a); L.archive_read_support_filter_all(a)
assert L.archive_read_open_filename(a, src.encode(), 65536) == 0, L.archive_error_string(a)
e = ctypes.c_void_p(); n = skip = total = 0; buf = ctypes.create_string_buffer(1 << 20)
while (r := L.archive_read_next_header(a, ctypes.byref(e))) in (0, -20):
    name = (L.archive_entry_pathname_utf8(e) or L.archive_entry_pathname(e)).decode('utf-8', 'replace').replace('\\', '/')
    p = (dst / name).resolve()
    if L.archive_entry_filetype(e) != 0o100000 or not p.is_relative_to(dst) or L.archive_entry_size(e) > 4e8 or total > 3e9:
        L.archive_read_data_skip(a); skip += L.archive_entry_filetype(e) != 0o040000; continue
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as o:
        while (k := L.archive_read_data(a, buf, len(buf))) > 0: o.write(buf.raw[:k])
        if k < 0: print('read error', name, L.archive_error_string(a))
    n += 1; total += p.stat().st_size
print(src, n, 'files', round(total / 1e6), 'MB, skipped', skip, 'last status', r, (L.archive_error_string(a) or b'').decode())
L.archive_read_free(a)
