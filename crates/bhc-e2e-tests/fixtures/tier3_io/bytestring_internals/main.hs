-- ByteString internals (spec/BHC-BRIEF-0007 step 2, binary's Get): a
-- qualified lazy `L.ByteString` in a signature is the lazy type;
-- Data.ByteString.Unsafe's unchecked operations and unsafeUseAsCString(Len);
-- strict splitAt and concat; a strict ByteString shown inside a tuple.
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.Char8 as LC
import qualified Data.ByteString.Unsafe as B
import Data.Word (Word8)
import Foreign.Ptr (castPtr)
import Foreign.Storable (peek, peekByteOff)

lazyLength :: L.ByteString -> Int
lazyLength = fromIntegral . L.length

strictOf :: L.ByteString -> B.ByteString
strictOf = L.toStrict

main :: IO ()
main = do
  let bs = BC.pack "hello, world"
  print (lazyLength (L.fromStrict (BC.pack "lazy!")), strictOf (L.fromStrict (BC.pack "abc")))
  putStrLn (LC.unpack (L.fromStrict (BC.pack "via LC.unpack")))
  print (B.unsafeTake 5 bs, B.unsafeDrop 7 bs, B.unsafeIndex bs 1, B.unsafeHead bs)
  w <- B.unsafeUseAsCString bs $ \p -> peek (castPtr p) :: IO Word8
  print w
  ws <- B.unsafeUseAsCStringLen (B.drop 7 bs) $ \(p, n) -> do
    a <- peekByteOff p 0 :: IO Word8
    b <- peekByteOff p (n - 1) :: IO Word8
    return (a, b, n)
  print ws
  print (B.splitAt 3 (BC.pack "abcdef"), B.splitAt 10 (BC.pack "ab"))
  print (B.concat [BC.pack "ab", B.empty, BC.pack "cd"], B.length (B.concat []))
