{-# LANGUAGE ScopedTypeVariables #-}
-- |
-- Module      : Foreign.Marshal.Array
-- Description : Marshalling Haskell lists to and from C arrays
-- License     : BSD-3-Clause
--
-- base's @Foreign.Marshal.Array@, over 'Storable'. An array is a pointer
-- to @n@ consecutive elements; the @0@ variants end it with a terminator
-- element.
--
-- = Differences from base
--
-- 'allocaArray' and 'withArray' allocate with 'mallocBytes' and free when
-- the action returns, not on the stack.
module Foreign.Marshal.Array
  ( -- * Allocation
    mallocArray
  , mallocArray0
  , allocaArray
  , allocaArray0
  , reallocArray
  , reallocArray0
  , callocArray
  , callocArray0
    -- * Marshalling
  , peekArray
  , peekArray0
  , pokeArray
  , pokeArray0
    -- * Combined allocation and marshalling
  , newArray
  , newArray0
  , withArray
  , withArray0
  , withArrayLen
  , withArrayLen0
    -- * Copying
  , copyArray
  , moveArray
    -- * Finding the length
  , lengthArray0
    -- * Indexing
  , advancePtr
  ) where

import Foreign.Marshal.Alloc (allocaBytes, callocBytes, free, mallocBytes, reallocBytes)
import Foreign.Marshal.Utils (copyBytes, moveBytes)
import Foreign.Ptr
import Foreign.Storable

-- The size of @n@ elements of the pointer's element type.
arrayBytes :: forall a. Storable a => Ptr a -> Int -> Int
arrayBytes _ n = n * sizeOf (undefined :: a)

-- | Room for @n@ elements, uninitialised.
mallocArray :: forall a. Storable a => Int -> IO (Ptr a)
mallocArray n = fmap castPtr (mallocBytes (n * sizeOf (undefined :: a)))

-- | Room for @n@ elements and a terminator.
mallocArray0 :: Storable a => Int -> IO (Ptr a)
mallocArray0 n = mallocArray (n + 1)

-- | Room for @n@ elements, zeroed.
callocArray :: forall a. Storable a => Int -> IO (Ptr a)
callocArray n = fmap castPtr (callocBytes (n * sizeOf (undefined :: a)))

-- | Room for @n@ elements and a terminator, zeroed.
callocArray0 :: Storable a => Int -> IO (Ptr a)
callocArray0 n = callocArray (n + 1)

-- | Run an action with room for @n@ elements, freed afterwards.
allocaArray :: forall a b. Storable a => Int -> (Ptr a -> IO b) -> IO b
allocaArray n f = allocaBytes (n * sizeOf (undefined :: a)) (f . castPtr)

-- | 'allocaArray' with room for a terminator.
allocaArray0 :: Storable a => Int -> (Ptr a -> IO b) -> IO b
allocaArray0 n = allocaArray (n + 1)

-- | Resize an array to @n@ elements.
reallocArray :: Storable a => Ptr a -> Int -> IO (Ptr a)
reallocArray p n = fmap castPtr (reallocBytes (castPtr p) (arrayBytes p n))

-- | Resize an array to @n@ elements and a terminator.
reallocArray0 :: Storable a => Ptr a -> Int -> IO (Ptr a)
reallocArray0 p n = reallocArray p (n + 1)

-- | The first @n@ elements.
--
-- ==== __Complexity__
--
-- * Time: O(n)
peekArray :: Storable a => Int -> Ptr a -> IO [a]
peekArray n p
  | n <= 0 = return []
  | otherwise = go (n - 1) []
  where
    go i acc
      | i < 0 = return acc
      | otherwise = do
          x <- peekElemOff p i
          go (i - 1) (x : acc)

-- | The elements up to the terminator.
peekArray0 :: (Storable a, Eq a) => a -> Ptr a -> IO [a]
peekArray0 marker p = do
  n <- lengthArray0 marker p
  peekArray n p

-- | Write the list's elements.
pokeArray :: Storable a => Ptr a -> [a] -> IO ()
pokeArray p xs = go 0 xs
  where
    go _ [] = return ()
    go i (y : ys) = pokeElemOff p i y >> go (i + 1) ys

-- | Write the list's elements and the terminator.
pokeArray0 :: Storable a => a -> Ptr a -> [a] -> IO ()
pokeArray0 marker p xs = do
  pokeArray p xs
  pokeElemOff p (length xs) marker

-- | A new array holding the list.
newArray :: Storable a => [a] -> IO (Ptr a)
newArray xs = do
  p <- mallocArray (length xs)
  pokeArray p xs
  return p

-- | A new array holding the list and the terminator.
newArray0 :: Storable a => a -> [a] -> IO (Ptr a)
newArray0 marker xs = do
  p <- mallocArray0 (length xs)
  pokeArray0 marker p xs
  return p

-- | Run an action with a temporary array holding the list.
withArray :: Storable a => [a] -> (Ptr a -> IO b) -> IO b
withArray xs f = withArrayLen xs (\_ p -> f p)

-- | 'withArray' with a terminator.
withArray0 :: Storable a => a -> [a] -> (Ptr a -> IO b) -> IO b
withArray0 marker xs f = withArrayLen0 marker xs (\_ p -> f p)

-- | Run an action with the list's length and a temporary array holding it.
withArrayLen :: Storable a => [a] -> (Int -> Ptr a -> IO b) -> IO b
withArrayLen xs f = do
  let n = length xs
  p <- mallocArray n
  pokeArray p xs
  r <- f n p
  free p
  return r

-- | 'withArrayLen' with a terminator (not counted in the length).
withArrayLen0 :: Storable a => a -> [a] -> (Int -> Ptr a -> IO b) -> IO b
withArrayLen0 marker xs f = do
  let n = length xs
  p <- mallocArray0 n
  pokeArray0 marker p xs
  r <- f n p
  free p
  return r

-- | Copy @n@ elements; the arrays must not overlap.
copyArray :: Storable a => Ptr a -> Ptr a -> Int -> IO ()
copyArray dst src n = copyBytes dst src (arrayBytes dst n)

-- | Copy @n@ elements; the arrays may overlap.
moveArray :: Storable a => Ptr a -> Ptr a -> Int -> IO ()
moveArray dst src n = moveBytes dst src (arrayBytes dst n)

-- | The number of elements before the terminator.
lengthArray0 :: (Storable a, Eq a) => a -> Ptr a -> IO Int
lengthArray0 marker p = go 0
  where
    go i = do
      x <- peekElemOff p i
      if x == marker then return i else go (i + 1)

-- | The address @n@ elements further on.
advancePtr :: forall a. Storable a => Ptr a -> Int -> Ptr a
advancePtr p n = p `plusPtr` (n * sizeOf (undefined :: a))
