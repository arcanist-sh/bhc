-- Storable is dictionary-passed (spec/BHC-BRIEF-0007): a Storable a =>
-- function works at any element type, a user instance (a record) is used
-- through it, and sizeOf (undefined :: T) does not evaluate its argument.
import Data.Int (Int16)
import Data.Word (Word16, Word32, Word8)
import Foreign.Marshal.Alloc (allocaBytes)
import Foreign.Ptr (Ptr, castPtr, plusPtr)
import Foreign.Storable

roundTrip :: Storable a => a -> IO a
roundTrip x = allocaBytes (sizeOf x) $ \p -> do
  poke (castPtr p) x
  peek (castPtr p)

readAt :: Storable a => Ptr Word8 -> Int -> IO a
readAt p off = peekByteOff p off

data Pair = Pair Word16 Word32 deriving Show

instance Storable Pair where
  sizeOf _ = 8
  alignment _ = 4
  peek p = do
    a <- peekByteOff p 0
    b <- peekByteOff p 4
    return (Pair a b)
  poke p (Pair a b) = pokeByteOff p 0 a >> pokeByteOff p 4 b

main :: IO ()
main = do
  a <- roundTrip (300 :: Word16)
  b <- roundTrip (-5 :: Int16)
  c <- roundTrip (2.5 :: Double)
  d <- roundTrip 'z'
  print (a, b, c, d)
  e <- roundTrip (Pair 7 70000)
  print e
  allocaBytes 16 $ \p -> do
    poke (castPtr p) (0x01020304 :: Word32)
    w <- readAt p 0 :: IO Word32
    lo <- readAt p 0 :: IO Word8
    print (w, lo, sizeOf (undefined :: Pair), sizeOf (0 :: Int16))
