-- Foreign memory (spec/BHC-BRIEF-0007 step 1): Ptr as an address word,
-- Storable peek/poke (and the ByteOff/ElemOff forms) at Word8/Int8/Int/
-- Double/Float/Word16/Int16/Word32, sizeOf, pointer arithmetic, malloc,
-- alloca and allocaBytes; a runtime Int8/Word16 prints through show.
import Data.Int (Int16, Int8)
import Data.Word (Word16, Word32, Word8)
import Foreign.Marshal.Alloc (alloca, allocaBytes, free, mallocBytes)
import Foreign.Ptr (Ptr, castPtr, minusPtr, nullPtr, plusPtr, ptrToIntPtr)
import Foreign.Storable (peek, peekByteOff, peekElemOff, poke, pokeByteOff, pokeElemOff, sizeOf)

main :: IO ()
main = do
  print (sizeOf (0 :: Int), sizeOf (0 :: Word8), sizeOf (0 :: Double), sizeOf 'c', sizeOf (0 :: Int16))
  print (ptrToIntPtr nullPtr)
  p <- mallocBytes 64 :: IO (Ptr Word8)
  pokeElemOff p 0 (200 :: Word8)
  pokeElemOff p 1 (17 :: Word8)
  a <- peekElemOff p 0
  b <- peekElemOff p 1
  print (a, b)
  let q = castPtr p :: Ptr Int8
  c <- peek q
  print c
  pokeByteOff p 8 (123456789 :: Int)
  pokeByteOff p 16 (2.5 :: Double)
  pokeByteOff p 24 (1.25 :: Float)
  pokeByteOff p 28 (65535 :: Word16)
  n <- peekByteOff p 8 :: IO Int
  d <- peekByteOff p 16 :: IO Double
  f <- peekByteOff p 24 :: IO Float
  w <- peekByteOff p 28 :: IO Word16
  s <- peekByteOff p 28 :: IO Int16
  print (n, d, f, w, s)
  print ((p `plusPtr` 10) `minusPtr` p)
  free p
  r <- alloca $ \ptr -> do
    poke ptr (42 :: Word32)
    v <- peek ptr
    return (v + 1)
  print r
  t <- allocaBytes 16 $ \ptr -> do
    poke (ptr :: Ptr Double) 3.75
    peek ptr
  print t
