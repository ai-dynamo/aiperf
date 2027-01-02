// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one registration form for every `linkme` registry slice.
//!
//! [`register!`](crate::register) places a typed value in a distributed
//! slice. Each slice owner wraps it in one `$crate`-anchored macro that fixes
//! the slice and element type (for example
//! [`register_descriptor!`](crate::register_descriptor)), so a call site
//! names only the literal it registers.

/// Register `value`, of type `ty`, in the `linkme` distributed slice `slice`.
///
/// The expansion is an anonymous `const` holding the slice's `static`, so any
/// number of registrations can share one module without a name collision. The
/// `static` needs its element type spelled out; a type that does not match the
/// slice's element type is a compile error.
///
/// The invoking crate depends on `linkme` directly: the expansion names
/// `::linkme`, and the slice attribute resolves it at the call site.
///
/// ```
/// #[linkme::distributed_slice]
/// static NAMES: [&'static str];
///
/// aiperf_core::register! { slice: NAMES, ty: &'static str, value: "first" }
/// aiperf_core::register! { slice: NAMES, ty: &'static str, value: "second" }
///
/// let mut names: Vec<&str> = NAMES.iter().copied().collect();
/// names.sort_unstable();
/// assert_eq!(names, ["first", "second"]);
/// ```
#[macro_export]
macro_rules! register {
    (slice: $slice:path, ty: $ty:ty, value: $value:expr $(,)?) => {
        const _: () = {
            #[::linkme::distributed_slice($slice)]
            static __REGISTRATION: $ty = $value;
        };
    };
}
