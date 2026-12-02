import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Chat With Your Docs — POC Workspace',
  description:
    'Three-column conversational document intelligence workspace powered by Next.js and Vercel AI SDK.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased selection:bg-blue-100 selection:text-blue-900">
        {children}
      </body>
    </html>
  );
}
