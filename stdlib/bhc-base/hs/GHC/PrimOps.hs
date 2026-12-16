{-# LANGUAGE MagicHash, RankNTypes, UnboxedTuples #-}
-- |
-- Module      : GHC.PrimOps
-- Description : GHC's comparison primops under bhc's boxed approximation
-- License     : BSD-3-Clause
--
-- bhc approximates an unboxed value by its boxed type (@Int#@ is 'Int',
-- @Char#@ is 'Char', @Addr#@ is @Ptr ()@). GHC's comparison primops answer
-- an @Int#@, 1 or 0, which 'isTrue#' turns into a 'Bool'; here they answer
-- that 'Int'. An import of @GHC.Exts@, @GHC.Base@ or @GHC.Prim@ also imports
-- these (the companion imports of @bhc-lower@).
module GHC.PrimOps
  ( isTrue#
  , tagToEnum#
  , (==#), (/=#), (<#), (<=#), (>#), (>=#)
  , (==##), (/=##), (<##), (<=##), (>##), (>=##)
  , eqChar#, neChar#, ltChar#, leChar#, gtChar#, geChar#
  , eqWord#, neWord#, ltWord#, leWord#, gtWord#, geWord#
  , eqFloat#, neFloat#, ltFloat#, leFloat#, gtFloat#, geFloat#
  , eqAddr#, neAddr#, ltAddr#, leAddr#, gtAddr#, geAddr#
    -- * Word and Int arithmetic and bits (boxed: @Word#@ is 'Word')
  , plusWord#
  , minusWord#
  , timesWord#
  , quotWord#
  , remWord#
  , quotRemWord#
  , timesWord2#
  , plusWord2#
  , and#
  , or#
  , xor#
  , not#
  , andI#
  , orI#
  , xorI#
  , notI#
  , uncheckedShiftL#
  , uncheckedShiftRL#
  , uncheckedIShiftL#
  , uncheckedIShiftRA#
  , uncheckedIShiftRL#
  , int2Word#
  , word2Int#
  , narrow8Word#
  , narrow16Word#
  , narrow32Word#
  , narrow8Int#
  , narrow16Int#
  , narrow32Int#
  , popCnt#
  , popCnt8#
  , popCnt16#
  , popCnt32#
  , popCnt64#
  , clz#
  , clz8#
  , clz16#
  , clz32#
  , clz64#
  , ctz#
  , ctz8#
  , ctz16#
  , ctz32#
  , ctz64#
  , byteSwap#
  , byteSwap16#
  , byteSwap32#
  , byteSwap64#
  , addIntC#
  , subIntC#
  , mulIntMayOflo#
    -- * List building (GHC.Exts, GHC.Base)
  , build
  , augment
  ) where

import Data.Bits (complement, countLeadingZeros, countTrailingZeros, popCount, shiftL, shiftR, xor, (.&.), (.|.))
import Foreign.Ptr (Ptr)

infix 4 ==#, /=#, <#, <=#, >#, >=#, ==##, /=##, <##, <=##, >##, >=##

-- | Whether a comparison primop's result is true (non-zero).
isTrue# :: Int -> Bool
isTrue# x = x /= 0

-- | The constructor of an enumeration with the given tag: GHC's
-- @tagToEnum# :: Int# -> a@, usually at 'Bool' (@tagToEnum# (x ==# y)@).
tagToEnum# :: Enum a => Int -> a
tagToEnum# = toEnum

bit :: Bool -> Int
bit True = 1
bit False = 0

(==#), (/=#), (<#), (<=#), (>#), (>=#) :: Int -> Int -> Int
a ==# b = bit (a == b)
a /=# b = bit (a /= b)
a <# b = bit (a < b)
a <=# b = bit (a <= b)
a ># b = bit (a > b)
a >=# b = bit (a >= b)

(==##), (/=##), (<##), (<=##), (>##), (>=##) :: Double -> Double -> Int
a ==## b = bit (a == b)
a /=## b = bit (a /= b)
a <## b = bit (a < b)
a <=## b = bit (a <= b)
a >## b = bit (a > b)
a >=## b = bit (a >= b)

eqChar#, neChar#, ltChar#, leChar#, gtChar#, geChar# :: Char -> Char -> Int
eqChar# a b = bit (a == b)
neChar# a b = bit (a /= b)
ltChar# a b = bit (a < b)
leChar# a b = bit (a <= b)
gtChar# a b = bit (a > b)
geChar# a b = bit (a >= b)

eqWord#, neWord#, ltWord#, leWord#, gtWord#, geWord# :: Word -> Word -> Int
eqWord# a b = bit (a == b)
neWord# a b = bit (a /= b)
ltWord# a b = bit (a < b)
leWord# a b = bit (a <= b)
gtWord# a b = bit (a > b)
geWord# a b = bit (a >= b)

eqFloat#, neFloat#, ltFloat#, leFloat#, gtFloat#, geFloat# :: Float -> Float -> Int
eqFloat# a b = bit (a == b)
neFloat# a b = bit (a /= b)
ltFloat# a b = bit (a < b)
leFloat# a b = bit (a <= b)
gtFloat# a b = bit (a > b)
geFloat# a b = bit (a >= b)

eqAddr#, neAddr#, ltAddr#, leAddr#, gtAddr#, geAddr# :: Ptr () -> Ptr () -> Int
eqAddr# a b = bit (a == b)
neAddr# a b = bit (a /= b)
ltAddr# a b = bit (a < b)
leAddr# a b = bit (a <= b)
gtAddr# a b = bit (a > b)
geAddr# a b = bit (a >= b)

-- | A list from its fold: @build g = g (:) []@ (no fusion in bhc).
--
-- Rank-1, at the one type bhc uses it at: GHC's @forall b.@ left @b@
-- abstract in the producer, so a recursive producer (random's
-- @buildRandoms@) was compiled without knowing it builds a list, and its
-- self-call in the tail ran eagerly, without end. Every producer the rank-2
-- type accepts, this one accepts too.
build :: ((a -> [a] -> [a]) -> [a] -> [a]) -> [a]
build g = g (:) []

-- | A list from its fold, in front of another: @augment g xs = g (:) xs@.
augment :: ((a -> [a] -> [a]) -> [a] -> [a]) -> [a] -> [a]
augment g xs = g (:) xs

-- ============================================================
-- Word and Int arithmetic and bits
-- ============================================================
--
-- Under bhc's boxed approximation a @Word#@ is a 'Word' and an @Int#@ an
-- 'Int', so these are the boxed operations (hashable's mixing functions use
-- 'timesWord2#', 'xor#' and 'byteSwap#').

plusWord#, minusWord#, timesWord#, quotWord#, remWord# :: Word -> Word -> Word
plusWord# = (+)
minusWord# = (-)
timesWord# = (*)
quotWord# = quot
remWord# = rem

-- | Quotient and remainder.
quotRemWord# :: Word -> Word -> (# Word, Word #)
quotRemWord# a b = (# quot a b, rem a b #)

-- | The full 128-bit product: (high word, low word).
timesWord2# :: Word -> Word -> (# Word, Word #)
timesWord2# a b =
  let lo32, hi32 :: Word -> Word
      lo32 x = x .&. 0xFFFFFFFF
      hi32 x = x `shiftR` 32
      (aH, aL, bH, bL) = (hi32 a, lo32 a, hi32 b, lo32 b)
      ll = aL * bL
      lh = aL * bH
      hl = aH * bL
      hh = aH * bH
      mid = hi32 ll + lo32 lh + lo32 hl
      lo = lo32 ll .|. (lo32 mid `shiftL` 32)
      hi = hh + hi32 lh + hi32 hl + hi32 mid
   in (# hi, lo #)

-- | The full sum: (carry, low word).
plusWord2# :: Word -> Word -> (# Word, Word #)
plusWord2# a b = let s = a + b in (# if s < a then 1 else 0, s #)

and#, or#, xor# :: Word -> Word -> Word
and# = (.&.)
or# = (.|.)
xor# = xor

not# :: Word -> Word
not# = complement

andI#, orI#, xorI# :: Int -> Int -> Int
andI# = (.&.)
orI# = (.|.)
xorI# = xor

notI# :: Int -> Int
notI# = complement

uncheckedShiftL#, uncheckedShiftRL# :: Word -> Int -> Word
uncheckedShiftL# = shiftL
uncheckedShiftRL# = shiftR

uncheckedIShiftL#, uncheckedIShiftRA#, uncheckedIShiftRL# :: Int -> Int -> Int
uncheckedIShiftL# = shiftL
uncheckedIShiftRA# = shiftR
uncheckedIShiftRL# a n = fromIntegral ((fromIntegral a :: Word) `shiftR` n)

int2Word# :: Int -> Word
int2Word# = fromIntegral

word2Int# :: Word -> Int
word2Int# = fromIntegral

-- Masked explicitly: bhc's 'fromIntegral' to a narrow type does not
-- truncate.
narrow8Word#, narrow16Word#, narrow32Word# :: Word -> Word
narrow8Word# w = w .&. 0xFF
narrow16Word# w = w .&. 0xFFFF
narrow32Word# w = w .&. 0xFFFFFFFF

-- The low bits, sign-extended.
narrow8Int#, narrow16Int#, narrow32Int# :: Int -> Int
narrow8Int# i = signExtend 8 i
narrow16Int# i = signExtend 16 i
narrow32Int# i = signExtend 32 i

signExtend :: Int -> Int -> Int
signExtend bits i = (i `shiftL` (64 - bits)) `shiftR` (64 - bits)

popCnt#, popCnt8#, popCnt16#, popCnt32#, popCnt64# :: Word -> Word
popCnt# w = fromIntegral (popCount w)
popCnt8# w = popCnt# (narrow8Word# w)
popCnt16# w = popCnt# (narrow16Word# w)
popCnt32# w = popCnt# (narrow32Word# w)
popCnt64# = popCnt#

clz#, clz8#, clz16#, clz32#, clz64# :: Word -> Word
clz# w = fromIntegral (countLeadingZeros w)
clz8# w = clz# (narrow8Word# w) - 56
clz16# w = clz# (narrow16Word# w) - 48
clz32# w = clz# (narrow32Word# w) - 32
clz64# = clz#

ctz#, ctz8#, ctz16#, ctz32#, ctz64# :: Word -> Word
ctz# w = fromIntegral (countTrailingZeros w)
ctz8# w = min 8 (ctz# w)
ctz16# w = min 16 (ctz# w)
ctz32# w = min 32 (ctz# w)
ctz64# = ctz#

-- | The bytes of the word in reverse order.
byteSwap#, byteSwap64# :: Word -> Word
byteSwap# w = foldl (\acc k -> (acc `shiftL` 8) .|. ((w `shiftR` (8 * k)) .&. 0xFF)) 0 [0 .. 7]
byteSwap64# = byteSwap#

byteSwap16#, byteSwap32# :: Word -> Word
byteSwap16# w = byteSwap# w `shiftR` 48
byteSwap32# w = byteSwap# w `shiftR` 32

-- | The sum and whether it overflowed (non-zero).
addIntC#, subIntC# :: Int -> Int -> (# Int, Int #)
addIntC# a b =
  let s = a + b
   in (# s, if (a >= 0) == (b >= 0) && (s >= 0) /= (a >= 0) then 1 else 0 #)
subIntC# a b =
  let d = a - b
   in (# d, if (a >= 0) /= (b >= 0) && (d >= 0) /= (a >= 0) then 1 else 0 #)

-- | Non-zero when the product may overflow.
mulIntMayOflo# :: Int -> Int -> Int
mulIntMayOflo# a b =
  let p = toInteger a * toInteger b
   in if p > toInteger (maxBound :: Int) || p < toInteger (minBound :: Int) then 1 else 0
