/// An integer-to-float conversion with accepted precision loss.
///
/// May round or overflow to infinity. Implemented only where standard [`From`] is not exact.
pub trait LossyFrom<FromT> {
    /// Converts to the nearest representable value.
    fn lossy_from(from: FromT) -> Self;
}

/// A named narrowing or clamping conversion.
///
/// Integer targets clamp out-of-range values and infinities; float-to-integer conversions truncate
/// toward zero and map NaN to zero. Floating-point narrowing retains normal rounding, NaN, and
/// overflow-to-infinity semantics.
pub trait SaturatingFrom<FromT> {
    /// Converts using the target's clamping or floating-point narrowing semantics.
    fn saturating_from(from: FromT) -> Self;
}

macro_rules! impl_lossy_from {
    ($($from:ty => $($to:ty),+;)+) => {$($(
        impl LossyFrom<$from> for $to {
            #[expect(
                clippy::cast_precision_loss,
                reason = "accepted precision loss is exactly what this trait exists to name"
            )]
            #[inline]
            fn lossy_from(from: $from) -> $to {
                from as $to
            }
        }
    )+)+};
}

impl_lossy_from! {
    u32 => f32;
    i32 => f32;
    u64 => f32, f64;
    i64 => f32, f64;
    u128 => f32, f64;
    i128 => f32, f64;
    usize => f32, f64;
    isize => f32, f64;
}

macro_rules! impl_saturating_from {
    ($($from:ty => $($to:ty),+;)+) => {
        $($(
            impl SaturatingFrom<$from> for $to {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the saturating semantics of `as` are exactly what this trait exists to name"
                )]
                #[inline]
                fn saturating_from(from: $from) -> $to {
                    from as $to
                }
            }
        )+)+
    };
}

macro_rules! impl_saturating_from_unsigned {
    ($($from:ty => $($to:ty),+;)+) => {
        $($(
            impl SaturatingFrom<$from> for $to {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "the saturating semantics of `as` are exactly what this trait exists to name — negatives clamp to zero"
                )]
                #[inline]
                fn saturating_from(from: $from) -> $to {
                    from as $to
                }
            }
        )+)+
    };
}

impl_saturating_from! {
    f32 => i8, i16, i32, i64, i128, isize;
    f64 => i8, i16, i32, i64, i128, isize;
    f64 => f32;
}

impl_saturating_from_unsigned! {
    f32 => u8, u16, u32, u64, u128, usize;
    f64 => u8, u16, u32, u64, u128, usize;
}

macro_rules! impl_saturating_from_signed {
    ($($from:ty => $($to:ty),+;)+) => {$($(
        impl SaturatingFrom<$from> for $to {
            #[inline]
            fn saturating_from(from: $from) -> $to {
                let non_neg = from.max(0);
                <$to>::try_from(non_neg).unwrap_or(<$to>::MAX)
            }
        }
    )+)+};
}

impl_saturating_from_signed! {
    i32 => u8, u16, u32, u64, usize;
    i64 => u32, u64, u128, usize;
    isize => u32, u64, usize;
}

macro_rules! impl_saturating_narrow {
    ($($from:ty => $($to:ty),+;)+) => {$($(
        impl SaturatingFrom<$from> for $to {
            #[inline]
            fn saturating_from(from: $from) -> $to {
                <$to>::try_from(from).unwrap_or(<$to>::MAX)
            }
        }
    )+)+};
}

impl_saturating_narrow! {
    usize => u8, u16, u32, i32, isize;
    u64 => u32, i32, i64, usize;
    u32 => u8, u16, i32;
    u16 => u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossy_from_rounds_to_nearest_float() {
        assert_eq!(f32::lossy_from(16_777_217_u32), 16_777_216.0);
        assert_eq!(f32::lossy_from(-16_777_217_i32), -16_777_216.0);
        assert_eq!(f64::lossy_from(u64::MAX), 1.844_674_407_370_955_2e19);
        assert_eq!(f32::lossy_from(u128::MAX), f32::INFINITY);
    }

    #[test]
    fn in_range_values_round_toward_zero() {
        assert_eq!(i32::saturating_from(1.9_f32), 1);
        assert_eq!(i32::saturating_from(-1.9_f32), -1);
        assert_eq!(u8::saturating_from(255.7_f64), 255);
    }

    #[test]
    fn out_of_range_values_saturate_at_bounds() {
        assert_eq!(i8::saturating_from(1.0e9_f32), i8::MAX);
        assert_eq!(i8::saturating_from(-1.0e9_f32), i8::MIN);
        assert_eq!(u8::saturating_from(-0.5_f32), 0);
        assert_eq!(u64::saturating_from(-1.0_f64), 0);
        assert_eq!(i32::saturating_from(f64::MAX), i32::MAX);
    }

    #[test]
    fn signed_sources_floor_at_zero_and_cap_narrow_targets() {
        assert_eq!(u32::saturating_from(-5_i32), 0);
        assert_eq!(u8::saturating_from(500_i32), u8::MAX);
        assert_eq!(usize::saturating_from(7_i32), 7);
        assert_eq!(u64::saturating_from(i64::MIN), 0);
    }

    #[test]
    fn unsigned_sources_cap_at_target_max() {
        assert_eq!(i32::saturating_from(7_u32), 7);
        assert_eq!(i32::saturating_from(u32::MAX), i32::MAX);
        assert_eq!(u8::saturating_from(300_usize), u8::MAX);
        assert_eq!(u32::saturating_from(u64::MAX), u32::MAX);
        assert_eq!(i64::saturating_from(u64::MAX), i64::MAX);
    }

    #[test]
    fn float_pair_narrows_with_as_semantics() {
        assert_eq!(f32::saturating_from(1.5_f64), 1.5_f32);
        assert_eq!(f32::saturating_from(f64::MAX), f32::INFINITY);
        assert!(f32::saturating_from(f64::NAN).is_nan());
    }

    #[test]
    fn non_finite_values_map_like_as() {
        assert_eq!(i16::saturating_from(f32::INFINITY), i16::MAX);
        assert_eq!(i16::saturating_from(f32::NEG_INFINITY), i16::MIN);
        assert_eq!(i64::saturating_from(f64::NAN), 0);
        assert_eq!(u32::saturating_from(f32::NAN), 0);
    }
}
