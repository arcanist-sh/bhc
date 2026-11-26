-- Data.ByteString.Lazy.Internal (spec/BHC-BRIEF-0007, binary's Get): the
-- lazy ByteString's Empty/Chunk constructors in patterns and expressions,
-- chunk, foldrChunks, the chunk sizes; strict ByteString elements are Word8
-- (head, unpack), and break/span split at the first matching byte.
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.Internal as L
import Data.Word (Word8)

chunks :: L.ByteString -> [B.ByteString]
chunks L.Empty = []
chunks (L.Chunk c rest) = c : chunks rest

countBytes :: L.ByteString -> Int
countBytes = L.foldrChunks (\c n -> B.length c + n) 0

firstByte :: B.ByteString -> Word8
firstByte = B.head

main :: IO ()
main = do
  let lbs = L.fromChunks [BC.pack "ab", BC.pack "cde"]
  print (chunks lbs)
  print (countBytes lbs)
  let built = L.chunk (BC.pack "x") (L.chunk B.empty (L.Chunk (BC.pack "yz") L.Empty))
  print (L.toChunks built)
  print (L.defaultChunkSize, L.smallChunkSize)
  print (firstByte (BC.pack "A"), B.unpack (BC.pack "hi"))
  print (B.break (== 44) (BC.pack "ab,cd"))
  print (B.span (/= 44) (BC.pack "ab,cd"), B.break (== 0) (BC.pack "xyz"))
