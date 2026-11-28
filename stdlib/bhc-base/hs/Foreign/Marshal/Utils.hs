-- |
-- Module      : Foreign.Marshal.Utils
-- Description : Marshalling helpers: copying and filling memory, Bool
-- License     : BSD-3-Clause
--
-- base's @Foreign.Marshal.Utils@. The byte operations go a byte at a time.
module Foreign.Marshal.Utils
  ( with
  , new
  , fromBool
  , toBool
  , maybeNew
  , maybeWith
  , maybePeek
  , withMany
  , copyBytes
  , moveBytes
  , fillBytes
  ) where

import Data.Word (Word8)
import Foreign.Marshal.Alloc (mallocBytes)
import Foreign.Ptr
import Foreign.Storable

-- | Run an action with a pointer to a fresh copy of the value.
with :: Storable a => a -> (Ptr a -> IO b) -> IO b
with x f = new x >>= f

-- | A fresh pointer to a copy of the value.
new :: Storable a => a -> IO (Ptr a)
new x = do
  p <- mallocBytes (sizeOf x)
  poke (castPtr p) x
  return (castPtr p)

-- | 1 for 'True', 0 for 'False'.
fromBool :: Num a => Bool -> a
fromBool False = 0
fromBool True = 1

-- | Whether the number is not 0.
toBool :: (Eq a, Num a) => a -> Bool
toBool = (/= 0)

-- | 'new' over 'Maybe': 'nullPtr' for 'Nothing'.
maybeNew :: (a -> IO (Ptr b)) -> Maybe a -> IO (Ptr b)
maybeNew _ Nothing = return nullPtr
maybeNew f (Just x) = f x

-- | 'with' over 'Maybe': 'nullPtr' for 'Nothing'.
maybeWith :: (a -> (Ptr b -> IO c) -> IO c) -> Maybe a -> (Ptr b -> IO c) -> IO c
maybeWith _ Nothing g = g nullPtr
maybeWith f (Just x) g = f x g

-- | 'Nothing' for 'nullPtr', else the peeked value.
maybePeek :: (Ptr a -> IO b) -> Ptr a -> IO (Maybe b)
maybePeek pk p
  | p == nullPtr = return Nothing
  | otherwise = fmap Just (pk p)

-- | Nest a @with@-style function over a list.
withMany :: (a -> (b -> res) -> res) -> [a] -> ([b] -> res) -> res
withMany _ [] f = f []
withMany withFoo (x : xs) f = withFoo x (\x' -> withMany withFoo xs (\xs' -> f (x' : xs')))

-- | Copy @n@ bytes; the areas must not overlap.
copyBytes :: Ptr a -> Ptr a -> Int -> IO ()
copyBytes dst src n = go 0
  where
    go i
      | i >= n = return ()
      | otherwise = do
          b <- peekByteOff src i :: IO Word8
          pokeByteOff dst i b
          go (i + 1)

-- | Copy @n@ bytes; the areas may overlap.
moveBytes :: Ptr a -> Ptr a -> Int -> IO ()
moveBytes dst src n
  | castPtr dst <= (castPtr src :: Ptr ()) = copyBytes dst src n
  | otherwise = go (n - 1)
  where
    go i
      | i < 0 = return ()
      | otherwise = do
          b <- peekByteOff src i :: IO Word8
          pokeByteOff dst i b
          go (i - 1)

-- | Fill @n@ bytes with the byte.
fillBytes :: Ptr a -> Word8 -> Int -> IO ()
fillBytes p b n = go 0
  where
    go i
      | i >= n = return ()
      | otherwise = pokeByteOff p i b >> go (i + 1)
