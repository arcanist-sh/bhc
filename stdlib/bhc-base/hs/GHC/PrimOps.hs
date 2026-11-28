{-# LANGUAGE MagicHash, RankNTypes #-}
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
  , (==#), (/=#), (<#), (<=#), (>#), (>=#)
  , (==##), (/=##), (<##), (<=##), (>##), (>=##)
  , eqChar#, neChar#, ltChar#, leChar#, gtChar#, geChar#
  , eqWord#, neWord#, ltWord#, leWord#, gtWord#, geWord#
  , eqFloat#, neFloat#, ltFloat#, leFloat#, gtFloat#, geFloat#
  , eqAddr#, neAddr#, ltAddr#, leAddr#, gtAddr#, geAddr#
    -- * List building (GHC.Exts, GHC.Base)
  , build
  , augment
  ) where

import Foreign.Ptr (Ptr)

infix 4 ==#, /=#, <#, <=#, >#, >=#, ==##, /=##, <##, <=##, >##, >=##

-- | Whether a comparison primop's result is true (non-zero).
isTrue# :: Int -> Bool
isTrue# x = x /= 0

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
build :: (forall b. (a -> b -> b) -> b -> b) -> [a]
build g = g (:) []

-- | A list from its fold, in front of another: @augment g xs = g (:) xs@.
augment :: (forall b. (a -> b -> b) -> b -> b) -> [a] -> [a]
augment g xs = g (:) xs
