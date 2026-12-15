-- bytestring's Builder: Semigroup/Monoid (<>, mempty, mconcat), the
-- encoders at their own argument types, Builder.Prim and Builder.Extra.
import qualified Data.ByteString.Builder as B
import qualified Data.ByteString.Builder.Extra as E
import qualified Data.ByteString.Builder.Prim as P
import Data.Word (Word16, Word32)
import System.IO (stdout)

header :: Word16 -> Word32 -> B.Builder
header tag len = B.word16BE tag <> B.word32LE len

main :: IO ()
main = do
  B.hPutBuilder stdout (P.primMapListBounded P.charUtf8 "héllo\n")
  B.hPutBuilder stdout (P.primFixed P.word8 65 <> P.primFixed (P.word8 P.>*< P.word8) (66, 67) <> P.primFixed P.char7 '\n')
  B.hPutBuilder stdout (header 0x4142 0x0A444443)
  B.hPutBuilder stdout (mconcat [B.char7 'x', mempty, B.charUtf8 'ü', E.flush] <> B.char7 '\n')
  B.hPutBuilder stdout (B.intDec 42 <> B.char7 ' ' <> B.word8Dec 7 <> B.string7 "\n")
