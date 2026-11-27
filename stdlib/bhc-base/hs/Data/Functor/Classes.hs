-- |
-- Module      : Data.Functor.Classes
-- Description : Liftings of Eq, Ord, Show and Read to unary and binary type constructors
-- License     : BSD-3-Clause
--
-- base's @Data.Functor.Classes@: 'Eq1', 'Ord1', 'Show1', 'Read1' and their
-- binary counterparts, the helpers instances are written with, and the
-- instances for 'Maybe', lists, 'Either', pairs and 'Identity'.
--
-- = Differences from base
--
-- 'Read1' and 'Read2' have only the @ReadS@-based methods
-- ('liftReadsPrec', 'liftReadList'), not the @ReadPrec@ ones. The element
-- list printers and readers are built from 'showsPrec' and 'readsPrec'
-- (bhc's 'showList' is typed as a @String@, and it has no 'readList').
module Data.Functor.Classes
  ( -- * Liftings of the prelude classes
    Eq1 (..)
  , eq1
  , Ord1 (..)
  , compare1
  , Show1 (..)
  , showsPrec1
  , Read1 (..)
  , readsPrec1
    -- * Binary liftings
  , Eq2 (..)
  , eq2
  , Ord2 (..)
  , compare2
  , Show2 (..)
  , showsPrec2
  , Read2 (..)
  , readsPrec2
    -- * Helpers for writing instances
  , showsUnaryWith
  , showsBinaryWith
  , readsData
  , readsUnaryWith
  , readsBinaryWith
  ) where

import Data.Functor.Identity (Identity (..))

-- | Lifting of 'Eq' to unary type constructors.
class Eq1 f where
  -- | Equality, given an equality for the elements.
  liftEq :: (a -> b -> Bool) -> f a -> f b -> Bool

-- | 'liftEq' with the elements' own '=='.
eq1 :: (Eq1 f, Eq a) => f a -> f a -> Bool
eq1 = liftEq (==)

-- | Lifting of 'Ord' to unary type constructors.
class Eq1 f => Ord1 f where
  -- | Comparison, given a comparison for the elements.
  liftCompare :: (a -> b -> Ordering) -> f a -> f b -> Ordering

-- | 'liftCompare' with the elements' own 'compare'.
compare1 :: (Ord1 f, Ord a) => f a -> f a -> Ordering
compare1 = liftCompare compare

-- | Lifting of 'Show' to unary type constructors.
class Show1 f where
  -- | 'showsPrec', given 'showsPrec' and 'showList' for the elements.
  liftShowsPrec :: (Int -> a -> ShowS) -> ([a] -> ShowS) -> Int -> f a -> ShowS
  -- | 'showList', given the same.
  liftShowList :: (Int -> a -> ShowS) -> ([a] -> ShowS) -> [f a] -> ShowS
  liftShowList sp sl xs = showListWith (liftShowsPrec sp sl 0) xs

-- | 'liftShowsPrec' with the elements' own 'showsPrec' and 'showList'.
showsPrec1 :: (Show1 f, Show a) => Int -> f a -> ShowS
showsPrec1 = liftShowsPrec showsPrec (showListWith (showsPrec 0))

-- | Lifting of 'Read' to unary type constructors.
class Read1 f where
  -- | 'readsPrec', given 'readsPrec' and 'readList' for the elements.
  liftReadsPrec :: (Int -> ReadS a) -> ReadS [a] -> Int -> ReadS (f a)
  -- | 'readList', given the same.
  liftReadList :: (Int -> ReadS a) -> ReadS [a] -> ReadS [f a]
  liftReadList rp rl = readListWith (liftReadsPrec rp rl 0)

-- | 'liftReadsPrec' with the elements' own 'readsPrec' and 'readList'.
readsPrec1 :: (Read1 f, Read a) => Int -> ReadS (f a)
readsPrec1 = liftReadsPrec readsPrec (readListWith (readsPrec 0))

-- | Lifting of 'Eq' to binary type constructors.
class Eq2 f where
  -- | Equality, given equalities for both arguments.
  liftEq2 :: (a -> b -> Bool) -> (c -> d -> Bool) -> f a c -> f b d -> Bool

-- | 'liftEq2' with the arguments' own '=='.
eq2 :: (Eq2 f, Eq a, Eq b) => f a b -> f a b -> Bool
eq2 = liftEq2 (==) (==)

-- | Lifting of 'Ord' to binary type constructors.
class Eq2 f => Ord2 f where
  -- | Comparison, given comparisons for both arguments.
  liftCompare2 :: (a -> b -> Ordering) -> (c -> d -> Ordering) -> f a c -> f b d -> Ordering

-- | 'liftCompare2' with the arguments' own 'compare'.
compare2 :: (Ord2 f, Ord a, Ord b) => f a b -> f a b -> Ordering
compare2 = liftCompare2 compare compare

-- | Lifting of 'Show' to binary type constructors.
class Show2 f where
  -- | 'showsPrec', given 'showsPrec' and 'showList' for both arguments.
  liftShowsPrec2
    :: (Int -> a -> ShowS) -> ([a] -> ShowS) -> (Int -> b -> ShowS) -> ([b] -> ShowS)
    -> Int -> f a b -> ShowS

-- | 'liftShowsPrec2' with the arguments' own 'showsPrec' and 'showList'.
showsPrec2 :: (Show2 f, Show a, Show b) => Int -> f a b -> ShowS
showsPrec2 = liftShowsPrec2 showsPrec (showListWith (showsPrec 0)) showsPrec (showListWith (showsPrec 0))

-- | Lifting of 'Read' to binary type constructors.
class Read2 f where
  -- | 'readsPrec', given 'readsPrec' and 'readList' for both arguments.
  liftReadsPrec2
    :: (Int -> ReadS a) -> ReadS [a] -> (Int -> ReadS b) -> ReadS [b] -> Int -> ReadS (f a b)

-- | 'liftReadsPrec2' with the arguments' own 'readsPrec' and 'readList'.
readsPrec2 :: (Read2 f, Read a, Read b) => Int -> ReadS (f a b)
readsPrec2 =
  liftReadsPrec2 readsPrec (readListWith (readsPrec 0)) readsPrec (readListWith (readsPrec 0))

-- | @showsUnaryWith sp name d x@: a constructor @name@ applied to one
-- argument shown with @sp@.
showsUnaryWith :: (Int -> a -> ShowS) -> String -> Int -> a -> ShowS
showsUnaryWith sp name d x =
  showParen (d > 10) (showString name . showChar ' ' . sp 11 x)

-- | A constructor applied to two arguments.
showsBinaryWith :: (Int -> a -> ShowS) -> (Int -> b -> ShowS) -> String -> Int -> a -> b -> ShowS
showsBinaryWith sp1 sp2 name d x y =
  showParen (d > 10) (showString name . showChar ' ' . sp1 11 x . showChar ' ' . sp2 11 y)

-- | Read a constructor application, parenthesized above precedence 10.
readsData :: (String -> ReadS a) -> Int -> ReadS a
readsData reader d = readParen (d > 10) (\r -> [res | (s, t) <- lex r, res <- reader s t])

-- | The reader of a constructor @name@ applied to one argument.
readsUnaryWith :: (Int -> ReadS a) -> String -> (a -> t) -> String -> ReadS t
readsUnaryWith rp name cons kw s = [(cons x, t) | kw == name, (x, t) <- rp 11 s]

-- | The reader of a constructor applied to two arguments.
readsBinaryWith
  :: (Int -> ReadS a) -> (Int -> ReadS b) -> String -> (a -> b -> t) -> String -> ReadS t
readsBinaryWith rp1 rp2 name cons kw s =
  [(cons x y, u) | kw == name, (x, t) <- rp1 11 s, (y, u) <- rp2 11 t]

-- A list shown with each element's shower, as `showList` shows it.
showListWith :: (a -> ShowS) -> [a] -> ShowS
showListWith _ [] s = "[]" ++ s
showListWith showx (x : xs) s = '[' : showx x (go xs)
  where
    go [] = ']' : s
    go (y : ys) = ',' : showx y (go ys)

-- A list read with each element's reader.
readListWith :: ReadS a -> ReadS [a]
readListWith rx = readParen False (\r -> [pr | ("[", s) <- lex r, pr <- readl s])
  where
    readl s = [([], t) | ("]", t) <- lex s] ++ [(x : xs, u) | (x, t) <- rx s, (xs, u) <- readl' t]
    readl' s = [([], t) | ("]", t) <- lex s] ++ [(x : xs, v) | (",", t) <- lex s, (x, u) <- rx t, (xs, v) <- readl' u]

instance Eq1 Maybe where
  liftEq _ Nothing Nothing = True
  liftEq eq (Just x) (Just y) = eq x y
  liftEq _ _ _ = False

instance Ord1 Maybe where
  liftCompare _ Nothing Nothing = EQ
  liftCompare _ Nothing (Just _) = LT
  liftCompare _ (Just _) Nothing = GT
  liftCompare cmp (Just x) (Just y) = cmp x y

instance Show1 Maybe where
  liftShowsPrec _ _ _ Nothing = showString "Nothing"
  liftShowsPrec sp _ d (Just x) = showsUnaryWith sp "Just" d x

instance Read1 Maybe where
  liftReadsPrec rp _ d s =
    [(Nothing, t) | ("Nothing", t) <- lex s]
      ++ readsData (readsUnaryWith rp "Just" Just) d s

instance Eq1 [] where
  liftEq _ [] [] = True
  liftEq eq (x : xs) (y : ys) = eq x y && liftEq eq xs ys
  liftEq _ _ _ = False

instance Ord1 [] where
  liftCompare _ [] [] = EQ
  liftCompare _ [] (_ : _) = LT
  liftCompare _ (_ : _) [] = GT
  liftCompare cmp (x : xs) (y : ys) = case cmp x y of
    EQ -> liftCompare cmp xs ys
    other -> other

instance Show1 [] where
  liftShowsPrec _ sl _ xs = sl xs

instance Read1 [] where
  liftReadsPrec _ rl _ = rl

instance Eq a => Eq1 (Either a) where
  liftEq = liftEq2 (==)

instance Ord a => Ord1 (Either a) where
  liftCompare = liftCompare2 compare

instance Show a => Show1 (Either a) where
  liftShowsPrec = liftShowsPrec2 showsPrec (showListWith (showsPrec 0))

instance Eq2 Either where
  liftEq2 e _ (Left x) (Left y) = e x y
  liftEq2 _ e (Right x) (Right y) = e x y
  liftEq2 _ _ _ _ = False

instance Ord2 Either where
  liftCompare2 c _ (Left x) (Left y) = c x y
  liftCompare2 _ _ (Left _) (Right _) = LT
  liftCompare2 _ _ (Right _) (Left _) = GT
  liftCompare2 _ c (Right x) (Right y) = c x y

instance Show2 Either where
  liftShowsPrec2 sp1 _ _ _ d (Left x) = showsUnaryWith sp1 "Left" d x
  liftShowsPrec2 _ _ sp2 _ d (Right x) = showsUnaryWith sp2 "Right" d x

instance Eq a => Eq1 ((,) a) where
  liftEq = liftEq2 (==)

instance Ord a => Ord1 ((,) a) where
  liftCompare = liftCompare2 compare

instance Show a => Show1 ((,) a) where
  liftShowsPrec = liftShowsPrec2 showsPrec (showListWith (showsPrec 0))

instance Eq2 (,) where
  liftEq2 e1 e2 (x1, y1) (x2, y2) = e1 x1 x2 && e2 y1 y2

instance Ord2 (,) where
  liftCompare2 c1 c2 (x1, y1) (x2, y2) = case c1 x1 x2 of
    EQ -> c2 y1 y2
    other -> other

instance Show2 (,) where
  liftShowsPrec2 sp1 _ sp2 _ _ (x, y) =
    showChar '(' . sp1 0 x . showChar ',' . sp2 0 y . showChar ')'

instance Eq1 Identity where
  liftEq eq (Identity x) (Identity y) = eq x y

instance Ord1 Identity where
  liftCompare cmp (Identity x) (Identity y) = cmp x y

instance Show1 Identity where
  liftShowsPrec sp _ d (Identity x) = showsUnaryWith sp "Identity" d x
