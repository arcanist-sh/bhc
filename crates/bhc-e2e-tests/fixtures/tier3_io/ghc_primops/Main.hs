{-# LANGUAGE MagicHash, UnboxedTuples, TypeFamilies #-}
-- GHC's state-token primops under bhc's boxed approximation (BHC-BRIEF-0007
-- step 3): the IO and ST constructors over state transformers, MutVar#,
-- byte arrays, boxed arrays and addresses; with GHC.ForeignPtr,
-- Data.Array.Byte, Foreign.Marshal.Utils, IsList and a PrimMonad-style
-- class whose associated type reduces across its uses.
module Main where

import Control.Monad.ST (ST, runST)
import Data.Array.Byte (ByteArray (..))
import Data.Word (Word8)
import Foreign.Marshal.Alloc (mallocBytes)
import Foreign.Marshal.Utils (copyBytes, fillBytes)
import Foreign.Ptr (Ptr)
import Foreign.Storable (peek, peekByteOff, poke)
import GHC.Exts
import GHC.ForeignPtr (ForeignPtr, mallocForeignPtrBytes, withForeignPtr)
import GHC.IO (IO (..))
import GHC.ST (ST (..))

class Monad m => PrimMonad m where
  type PrimState m
  primitive :: (State# (PrimState m) -> (# State# (PrimState m), a #)) -> m a

instance PrimMonad IO where
  type PrimState IO = RealWorld
  primitive = IO

instance PrimMonad (ST s) where
  type PrimState (ST s) = s
  primitive = ST

newCounter :: PrimMonad m => Int -> m (MutVarBox (PrimState m))
newCounter n = primitive (\s -> case newMutVar# n s of
  (# s1, v #) -> (# s1, MutVarBox v #))

data MutVarBox s = MutVarBox (MutVar# s Int)

bump :: PrimMonad m => MutVarBox (PrimState m) -> m Int
bump (MutVarBox v) = primitive (\s -> case readMutVar# v s of
  (# s1, x #) -> case writeMutVar# v (x + 1) s1 of
    s2 -> (# s2, x + 1 #))

sumST :: [Int] -> Int
sumST xs = runST (do
  c <- newCounter 0
  mapM_ (\_ -> bump c) xs
  bump c)

bytes :: Int -> ByteArray
bytes n = runST (ST (\s -> case newByteArray# (n * 8) s of
  (# s1, mba #) -> case fill mba 0 s1 of
    s2 -> case unsafeFreezeByteArray# mba s2 of
      (# s3, ba #) -> (# s3, ByteArray ba #)))
  where
    fill mba i s
      | i >= n = s
      | otherwise = fill mba (i + 1) (writeIntArray# mba i (i * i) s)

boxed :: [String]
boxed = runST (ST (\s -> case newArray# 3 "x" s of
  (# s1, arr #) -> case writeArray# arr 1 "y" s1 of
    s2 -> case unsafeFreezeArray# arr s2 of
      (# s3, frozen #) -> (# s3, [e | i <- [0 .. sizeofArray# frozen - 1], (# e #) <- [indexArray# frozen i]] #)))

lessThan :: Int -> Int -> Bool
lessThan (I# a) (I# b) = isTrue# (a <# b)

main :: IO ()
main = do
  c <- newCounter 41
  bump c >>= print
  print (sumST [1, 2, 3])
  let ByteArray ba = bytes 4
  print [I# (indexIntArray# ba i) | i <- [0 .. 3]]
  print (sizeofByteArray# ba, bytes 2 == bytes 2, bytes 1)
  print boxed
  print (lessThan 1 2, lessThan 3 2)
  fp <- mallocForeignPtrBytes 8 :: IO (ForeignPtr Int)
  withForeignPtr fp (\p -> poke p 7 >> peek p) >>= print
  p <- mallocBytes 8 :: IO (Ptr Word8)
  q <- mallocBytes 8 :: IO (Ptr Word8)
  fillBytes p 9 4
  copyBytes q p 4
  mapM (peekByteOff q) [0 .. 3] >>= (print :: [Word8] -> IO ())
  print (toList (fromList [3, 1, 2] :: [Int]))
