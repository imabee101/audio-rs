//! Loads the built library the way an audio app does and drives the CLAP and VST3 interfaces.
//! Methods are called by raw vtable slot, independently of the definitions in `src/`.

use apollo_voice::ApolloProcessor;
use std::ffi::{c_char, c_void, CStr};
use std::mem::transmute;
use std::path::PathBuf;
use std::ptr;

type P = *mut c_void;

#[cfg(unix)]
unsafe fn load(path: &str, symbol: &CStr) -> P {
    extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> P;
        fn dlsym(lib: P, name: *const c_char) -> P;
    }
    let path = std::ffi::CString::new(path).unwrap();
    let lib = dlopen(path.as_ptr(), 2);
    assert!(!lib.is_null(), "library failed to load");
    dlsym(lib, symbol.as_ptr())
}
#[cfg(windows)]
unsafe fn load(path: &str, symbol: &CStr) -> P {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(path: *const u16) -> P;
        fn GetProcAddress(lib: P, name: *const c_char) -> P;
    }
    let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
    let lib = LoadLibraryW(path.as_ptr());
    assert!(!lib.is_null(), "library failed to load");
    GetProcAddress(lib, symbol.as_ptr())
}

fn library() -> String {
    let name = if cfg!(windows) {
        "apollo_voice.dll"
    } else if cfg!(target_os = "macos") {
        "libapollo_voice.dylib"
    } else {
        "libapollo_voice.so"
    };
    // Older cargo puts this test and the library together in `deps/`. Newer cargo gives each
    // its own `<hash>/out/`, side by side. Take the newest, which is the one built for this run.
    let dir: PathBuf = std::env::current_exe().unwrap().parent().unwrap().into();
    let units = dir.ancestors().nth(2).unwrap();
    let siblings = std::fs::read_dir(units).unwrap().flatten().map(|e| e.path().join("out").join(name));
    let newest = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
    let path = Some(dir.join(name))
        .filter(|p| p.exists())
        .or_else(|| siblings.filter(|p| p.exists()).max_by_key(newest))
        .expect("cdylib not built");
    path.to_str().unwrap().to_string()
}

fn symbol(name: &CStr) -> P {
    let p = unsafe { load(&library(), name) };
    assert!(!p.is_null(), "missing export {name:?}");
    p
}

fn test_signal(n: usize) -> (Vec<f32>, Vec<f32>) {
    let f = |i: usize, k: f32| (i as f32 * 0.018 * k).sin() * 0.05 + (i as f32 * 0.3).sin() * 0.004;
    (
        (0..n).map(|i| f(i, 1.0)).collect(),
        (0..n).map(|i| f(i, 2.0)).collect(),
    )
}

fn expected(rate: f64, l: &[f32], r: &[f32]) -> Vec<u32> {
    let mut dsp = ApolloProcessor::new(rate);
    l.iter()
        .zip(r)
        .map(|(l, r)| dsp.process_sample((l + r) * 0.5).to_bits())
        .collect()
}

const BLOCKS: [usize; 5] = [1, 64, 511, 1024, 480];

unsafe fn at(base: P, word: usize) -> P {
    *(base as *const P).add(word)
}

#[test]
fn clap_plugin_matches_core() {
    unsafe {
        let entry = symbol(c"clap_entry");
        // clap_version is three u32s, padded to two words.
        let init: extern "C" fn(*const c_char) -> bool = transmute(at(entry, 2));
        assert!(init(c"/tmp".as_ptr()));
        let get_factory: extern "C" fn(*const c_char) -> P = transmute(at(entry, 4));
        assert!(get_factory(c"nope".as_ptr()).is_null());
        let factory = get_factory(c"clap.plugin-factory".as_ptr());
        let count: extern "C" fn(P) -> u32 = transmute(at(factory, 0));
        assert_eq!(count(factory), 1);
        let describe: extern "C" fn(P, u32) -> P = transmute(at(factory, 1));
        let desc = describe(factory, 0);
        assert_eq!(CStr::from_ptr(at(desc, 3) as _), c"Apollo Voice");
        let create: extern "C" fn(P, P, *const c_char) -> P = transmute(at(factory, 2));
        assert!(create(factory, ptr::null_mut(), c"nope".as_ptr()).is_null());

        let p = create(factory, ptr::null_mut(), at(desc, 2) as _);
        let simple = |slot: usize| -> extern "C" fn(P) -> bool { transmute(at(p, slot)) };
        assert!(simple(2)(p)); // init
        let extension: extern "C" fn(P, *const c_char) -> P = transmute(at(p, 10));
        assert!(extension(p, c"clap.gui".as_ptr()).is_null());

        let ports = extension(p, c"clap.audio-ports".as_ptr());
        let ports_get: extern "C" fn(P, u32, bool, P) -> bool = transmute(at(ports, 1));
        let mut info = [0u32; 80];
        assert!(ports_get(p, 0, true, info.as_mut_ptr() as P));
        assert_eq!(info[1 + 64 + 1], 2, "channel count");

        let rate = 44_100.0;
        let activate: extern "C" fn(P, f64, u32, u32) -> bool = transmute(at(p, 4));
        assert!(activate(p, rate, 1, 1024));
        assert!(simple(6)(p)); // start_processing
        let latency = extension(p, c"clap.latency".as_ptr());
        let latency_get: extern "C" fn(P) -> u32 = transmute(at(latency, 0));
        assert_eq!(latency_get(p) as usize, ApolloProcessor::new(rate).latency_samples());

        let (mut l, mut r) = test_signal(30_000);
        let want = expected(rate, &l, &r);
        let process: extern "C" fn(P, P) -> i32 = transmute(at(p, 9));
        let mut pos = 0;
        for n in BLOCKS.iter().cycle().copied() {
            if pos + n > l.len() {
                break;
            }
            // In place, as many hosts do.
            let mut chans = [l.as_mut_ptr().add(pos), r.as_mut_ptr().add(pos)];
            let bus: [usize; 4] = [chans.as_mut_ptr() as usize, 0, 2, 0];
            let mut bus_out = bus;
            let data: [usize; 8] = [
                0,
                n,
                0,
                bus.as_ptr() as usize,
                bus_out.as_mut_ptr() as usize,
                1 | 1 << 32,
                0,
                0,
            ];
            assert_eq!(process(p, data.as_ptr() as P), 1);
            pos += n;
        }
        for i in 0..pos {
            assert_eq!(l[i].to_bits(), want[i], "sample {i}");
            assert_eq!(r[i].to_bits(), want[i], "sample {i}");
        }
        simple(7)(p);
        simple(5)(p);
        simple(3)(p); // destroy
    }
}

/// Interface IDs in their written form, converted the way the platform stores them.
fn iid(text: &str) -> [u8; 16] {
    let hex: String = text.chars().filter(|c| *c != '-').collect();
    let mut b: Vec<u8> = (0..16)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect();
    if cfg!(windows) {
        b[0..4].reverse();
        b[4..6].reverse();
        b[6..8].reverse();
    }
    b.try_into().unwrap()
}

#[test]
fn vst3_plugin_matches_core() {
    unsafe {
        #[cfg(target_os = "linux")]
        symbol(c"ModuleEntry");
        #[cfg(target_os = "macos")]
        symbol(c"bundleEntry");
        let get_factory: extern "system" fn() -> P = transmute(symbol(c"GetPluginFactory"));
        let factory = get_factory();
        let m = |obj: P, slot: usize| at(at(obj, 0), slot);
        type Query = extern "system" fn(P, *const [u8; 16], *mut P) -> i32;
        type Count = extern "system" fn(P) -> u32;

        let mut f2 = ptr::null_mut();
        let q: Query = transmute(m(factory, 0));
        assert_eq!(q(factory, &iid("0007B650-F24B-4C0B-A464-EDB9F00B2ABB"), &mut f2), 0);
        assert_ne!(q(factory, &iid("4555A2AB-C123-4E57-9B12-291036878931"), &mut f2), 0);
        let class_info: extern "system" fn(P, i32, P) -> i32 = transmute(m(factory, 5));
        let mut info = [0u8; 116];
        assert_eq!(class_info(factory, 0, info.as_mut_ptr() as P), 0);
        assert_eq!(&info[20..38], b"Audio Module Class");
        assert_eq!(&info[52..65], b"Apollo Voice\0");

        let create: extern "system" fn(P, *const u8, *const [u8; 16], *mut P) -> i32 =
            transmute(m(factory, 6));
        let mut comp = ptr::null_mut();
        let component = iid("E831FF31-F2D5-4301-928E-BBEE25697802");
        assert_eq!(create(factory, info.as_ptr(), &component, &mut comp), 0);
        let q: Query = transmute(m(comp, 0));
        let (mut proc_, mut ctrl, mut back) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        assert_eq!(q(comp, &iid("42043F99-B7DA-453C-A569-E79D9AAEC33D"), &mut proc_), 0);
        assert_eq!(q(comp, &iid("DCD7BBE3-7742-448D-A874-AACC979C759E"), &mut ctrl), 0);
        // Identity: asking any interface for IUnknown gives the same pointer.
        let unknown = iid("00000000-0000-0000-C000-000000000046");
        for p in [comp, proc_, ctrl] {
            let q: Query = transmute(m(p, 0));
            assert_eq!(q(p, &unknown, &mut back), 0);
            assert_eq!(back, comp);
            let release: Count = transmute(m(back, 2));
            assert_eq!(release(back), 3);
        }
        let params: extern "system" fn(P) -> i32 = transmute(m(ctrl, 8));
        assert_eq!(params(ctrl), 0);

        let mut bus = [0u32; 70];
        let bus_info: extern "system" fn(P, i32, i32, i32, P) -> i32 = transmute(m(comp, 8));
        assert_eq!(bus_info(comp, 0, 1, 0, bus.as_mut_ptr() as P), 0);
        assert_eq!((bus[1], bus[2]), (1, 2));

        // Mono in and out is accepted, 5.1 is not, and stereo is restored.
        let arrange: extern "system" fn(P, *const u64, i32, *const u64, i32) -> i32 =
            transmute(m(proc_, 3));
        assert_eq!(arrange(proc_, &(1 << 19), 1, &(1 << 19), 1), 0);
        assert_eq!(arrange(proc_, &0x3F, 1, &0x3F, 1), 1);
        assert_eq!(arrange(proc_, &3, 1, &3, 1), 0);

        let rate = 96_000.0f64;
        let setup: [u64; 3] = [0, 1024, rate.to_bits()];
        let set_up: extern "system" fn(P, P) -> i32 = transmute(m(proc_, 7));
        assert_eq!(set_up(proc_, setup.as_ptr() as P), 0);
        let set_active: extern "system" fn(P, u8) -> i32 = transmute(m(comp, 11));
        assert_eq!(set_active(comp, 1), 0);
        let latency: Count = transmute(m(proc_, 6));
        assert_eq!(latency(proc_) as usize, ApolloProcessor::new(rate).latency_samples());

        let (mut l, mut r) = test_signal(30_000);
        let want = expected(rate, &l, &r);
        let process: extern "system" fn(P, P) -> i32 = transmute(m(proc_, 9));
        assert_eq!(process(proc_, [0u64; 11].as_ptr() as P), 0, "empty flush block");
        let mut pos = 0;
        for n in BLOCKS.iter().cycle().copied() {
            if pos + n > l.len() {
                break;
            }
            let mut chans = [l.as_mut_ptr().add(pos), r.as_mut_ptr().add(pos)];
            let bus: [usize; 3] = [2, 0, chans.as_mut_ptr() as usize];
            let mut bus_out = bus;
            let data: [usize; 11] = [
                0,
                n | 1 << 32,
                1,
                bus.as_ptr() as usize,
                bus_out.as_mut_ptr() as usize,
                0,
                0,
                0,
                0,
                0,
                0,
            ];
            assert_eq!(process(proc_, data.as_ptr() as P), 0);
            pos += n;
        }
        for i in 0..pos {
            assert_eq!(l[i].to_bits(), want[i], "sample {i}");
            assert_eq!(r[i].to_bits(), want[i], "sample {i}");
        }

        assert_eq!(set_active(comp, 0), 0);
        for (p, left) in [(ctrl, 2), (proc_, 1), (comp, 0)] {
            let release: Count = transmute(m(p, 2));
            assert_eq!(release(p), left);
        }
    }
}
