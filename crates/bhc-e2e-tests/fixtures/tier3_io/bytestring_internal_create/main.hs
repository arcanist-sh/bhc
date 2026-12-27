{-# LANGUAGE ScopedTypeVariables #-}
module Main where
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C
import Data.ByteString.Internal (create, createAndTrim, mallocByteString, toForeignPtr, fromForeignPtr, unsafeCreate, w2c, c2w)
import Foreign.ForeignPtr
import Foreign.Storable
import Data.Word
main :: IO ()
main = do
  b <- create 3 (\p -> mapM_ (\i -> pokeByteOff p i (fromIntegral i + 65 :: Word8)) [0 .. 2])
  print b
  c <- createAndTrim 5 (\p -> pokeByteOff p 0 (c2w 'z') >> return 1)
  print c
  let (fp, off, n) = toForeignPtr (C.pack "hello")
  print (off, n)
  print (fromForeignPtr fp 1 3)
  fq <- mallocByteString 4
  withForeignPtr fq (\p -> poke p (c2w 'q'))
  print (w2c (B.head (fromForeignPtr fq 0 1)))
  print (unsafeCreate 2 (\p -> pokeByteOff p 0 (48 :: Word8) >> pokeByteOff p 1 (49 :: Word8)))
