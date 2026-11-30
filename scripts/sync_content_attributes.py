attributes_to_sync = [
    'image',
    'sitemap_exclude',
    'private',
    'videoUrl',
    'videoPoster',
    'videoEnabled',
    'skip_linkbuilding',
    'youtubeVideoID',
    'tags',
    'categories',
    'brands',
    'brandCompanyName',
    'contactAddress',
    'contactEmail',
    'contactPhone',
    'getSupportUrl',
    'brandUrl',
    'youtubeVideoID',
    'date',  # the publish date; `lastmod` is not synced - an English edit does not modify a translation
    'homePageUrl',
    'images',
    'price',
    'ai-image-generator',
    'effects',
    'models',
    'characterImages',
    'originalCharacterImage',
    'monthlyPrice',
    'annualPrice',
    'ctaHoverBorderColor',
    'ctaBorderColor',
    'featureCategories.features.tiersComparison',
    'tiersComparison',
    'components'
]

#unset_attributes = [ 'cards' ]
unset_attributes = [  ]

import os
import re
import tomllib
from pathlib import Path
import datetime
from toml_frontmatter import safe_toml_dumps
from taxonomy_keys import load_protected_keys

# Base content directory
content_dir = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../content')))
en_content_dir = content_dir / 'en'

# Taxonomy values and identifier params must match English in every language;
# the site's own taxonomies and identifierKeys are added to the list.
# See taxonomy_keys.
for _key in load_protected_keys(content_dir.parent):
    if _key not in attributes_to_sync:
        attributes_to_sync.append(_key)

def extract_front_matter(file_path):
    """Extract TOML front matter from markdown file"""
    # utf-8-sig strips a leading BOM if present. Without this, a BOM defeats the
    # `^\s*\+\+\+` match below (the BOM is not whitespace), the front matter parses
    # as empty, and callers wrongly prepend a fresh `+++ date +++` block — producing
    # a broken double front matter.
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        content = f.read()
    
    # Look for front matter between +++ delimiters
    match = re.match(r'^\s*\+\+\+\s*\n*(.*?)\n*\+\+\+\s*\n*', content, re.DOTALL)
    if match:
        front_matter_text = match.group(1)
        try:
            front_matter = tomllib.loads(front_matter_text)
            remaining_content = content[match.end():]
            return front_matter, remaining_content
        except tomllib.TOMLDecodeError as e:
            print(f"Error parsing front matter in {file_path}: {e}")
            raise e
    return {}, content

def update_front_matter(file_path, updated_front_matter, remaining_content):
    """Update TOML front matter in markdown file"""
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write('+++\n')
        f.write(safe_toml_dumps(updated_front_matter))
        f.write('\n+++\n')
        f.write(remaining_content)
    
def process_file(en_file_path):
    """Process a single English file and update corresponding translations"""
    # Get relative path from content/en
    rel_path = en_file_path.relative_to(en_content_dir)
    
    # Extract front matter from English file
    try:
        en_front_matter, remaining_content = extract_front_matter(en_file_path)
    except tomllib.TOMLDecodeError as e:
        print(f"!!!!! Error processing {en_file_path}: {e}")
        return

    if 'date' not in en_front_matter:
        # UTC with a Z: Hugo reads a time without a zone as UTC, so a local
        # time would put the page into the future and drop it from the build.
        en_front_matter['date'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        update_front_matter(en_file_path, en_front_matter, remaining_content)

    # unset attributes we don't want
    for attr in unset_attributes:
        if attr in en_front_matter:
            del en_front_matter[attr]
            update_front_matter(en_file_path, en_front_matter, remaining_content)

    # Create a dictionary with only the attributes we want to sync
    sync_attributes = {}
    for attr in attributes_to_sync:
        if attr in en_front_matter:
            sync_attributes[attr] = en_front_matter[attr]
    
    if not sync_attributes:
        return  # Nothing to sync
    
    # Find corresponding files in other language directories
    for lang_dir in content_dir.iterdir():
        if lang_dir.is_dir() and lang_dir.name != 'en':
            translated_file = lang_dir / rel_path

            if translated_file.exists():
                # Extract front matter from translated file
                try:
                    translated_front_matter, remaining_content = extract_front_matter(translated_file)

                    # Update front matter with synced attributes
                    updated = False
                    for attr, value in sync_attributes.items():
                        if translated_front_matter.get(attr) != value:
                            translated_front_matter[attr] = value
                            updated = True

                    # Remove unset attributes
                    for attr in unset_attributes:
                        if attr in translated_front_matter:
                            del translated_front_matter[attr]
                            updated = True

                    if updated:
                        update_front_matter(translated_file, translated_front_matter, remaining_content)
                except Exception as e:
                    print(f"Error processing {translated_file}: {e}")
                    continue

def main():
    # Find all markdown files in the English content directory
    for file_path in en_content_dir.glob('**/*.md'):
        if file_path.is_file():
            process_file(file_path)
    
    print("Content attributes sync complete.")

if __name__ == "__main__":
    main()
